//! `atlas.calibration/1` —— 用已有实验矩阵校准「训练前特征 → 增益」的线性先验。
//!
//! 这不是训练器，也不是自动调参：它只回答一个问题——**在已有 75 个格子上，
//! 这些训练前可测量量能在多大程度上复现同语料内的模型排序**。
//! 因此校验用 leave-one-corpus-out：留出一整个语料，拟合其余语料，再在留出语料内
//! 算 Spearman。用同一批数据既拟合又评分会高估，这里不允许。
//!
//! 所有区间来自 LOCO 残差的分位数；seed 噪声单独由实验矩阵的 `seed_spread.p90`
//! 传入，二者在筛选层合并成零假设带。

mod loco;
mod ridge;

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::probe::{weighted_rank_energy, ProbeArtifact};
use crate::profile::{CorpusProfile, ProfileError};
use crate::stats;

pub use ridge::{predict, predict_with};

/// 校准产物的 schema 标识。
pub const SCHEMA_CALIBRATION: &str = "atlas.calibration/1";

/// 特征名。顺序就是权重向量的顺序，**改顺序必须改版本号**。
pub const FEATURE_NAMES: [&str; 10] = [
    "baseline_bpc",
    "log_params",
    "grad_snr",
    "rank_energy",
    "coverage4",
    "entropy_bpc",
    "repeat4",
    "linearized_gain_bpc",
    "ngram_ceiling_bpc",
    "baseline_hit",
];

/// 固定特征向量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FeatureVector {
    /// baseline 的 bits-per-char（跨 tokenizer 的唯一共同锚）。
    pub baseline_bpc: f64,
    /// `ln(参数量)`。
    pub log_params: f64,
    /// 总梯度范数的 `mean/std`。
    pub grad_snr: f64,
    /// 低秩目标模块的加权前-r 奇异能量占比。
    pub rank_energy: f64,
    /// 留出 4-gram 在训练集中的覆盖率。
    pub coverage4: f64,
    /// 训练段 unigram 熵（bits/token）换算到 bits/char。
    pub entropy_bpc: f64,
    /// 训练段 4-gram 自重复率。
    pub repeat4: f64,
    /// 线性化可降 loss（bits/char）。
    pub linearized_gain_bpc: f64,
    /// n-gram 零训练上限（bits/char）。
    pub ngram_ceiling_bpc: f64,
    /// baseline top-1 命中率。
    pub baseline_hit: f64,
}

impl FeatureVector {
    /// 从探针 + 语料画像构造；两者必须属于同一个 (模型, 语料)。
    /// 缺必需阶数的 n-gram 实测统计 ⇒ 报错（缺失不是 0，不得补零伪造语料测量）。
    pub fn from_measurements(probe: &ProbeArtifact, profile: &CorpusProfile) -> Result<Self, ProfileError> {
        let tpc = profile.split.tokens_per_char;
        let bpc = |nll: f64| nll * tpc / std::f64::consts::LN_2;
        Ok(FeatureVector {
            baseline_bpc: probe.eval.baseline_bpc,
            log_params: (probe.model.n_params as f64).ln(),
            grad_snr: probe.gradient.snr,
            rank_energy: weighted_rank_energy(probe),
            coverage4: coverage(profile, "4")?,
            entropy_bpc: profile.tokens.unigram_entropy_bits * tpc,
            repeat4: repeat(profile, "4")?,
            linearized_gain_bpc: bpc(probe.gradient.linearized_gain.value),
            ngram_ceiling_bpc: profile.ngram.ceiling.bpc,
            baseline_hit: probe.eval.baseline_hit,
        })
    }

    /// 按 `FEATURE_NAMES` 的顺序取值。
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.baseline_bpc,
            self.log_params,
            self.grad_snr,
            self.rank_energy,
            self.coverage4,
            self.entropy_bpc,
            self.repeat4,
            self.linearized_gain_bpc,
            self.ngram_ceiling_bpc,
            self.baseline_hit,
        ]
    }
}

fn coverage(profile: &CorpusProfile, order: &str) -> Result<f64, ProfileError> {
    profile.ngram.coverage.get(order).copied().ok_or_else(|| ProfileError::MissingNgramStatistic {
        statistic: "coverage".into(),
        order: order.into(),
    })
}

fn repeat(profile: &CorpusProfile, order: &str) -> Result<f64, ProfileError> {
    profile.ngram.self_repeat.get(order).copied().ok_or_else(|| ProfileError::MissingNgramStatistic {
        statistic: "self_repeat".into(),
        order: order.into(),
    })
}

/// 一个训练格子的观测：训练前特征 + 训练后实测增益。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Observation {
    /// 模型名。
    pub model: String,
    /// 语料名。
    pub corpus: String,
    /// 训练前特征。
    pub features: FeatureVector,
    /// 实测增益（bits/char）：`mean_gain_nll × tokens_per_char / ln 2`。
    pub target_bpc: f64,
}

/// 标准化参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Standardizer {
    /// 训练折均值。
    pub mean: f64,
    /// 训练折标准差（0 时置 1）。
    pub std: f64,
}

/// 拟合质量（同一批数据，仅作诊断，不作为验收）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitStats {
    /// 决定系数。
    pub r2: f64,
    /// 样本内 Spearman。
    pub spearman: f64,
    /// 平均绝对误差（bits/char）。
    pub mae: f64,
}

/// 单个语料的 LOCO 结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorpusLoco {
    /// 该语料的格子数。
    pub n: usize,
    /// 留出预测的 Spearman（n<3 时 NaN）。
    pub spearman: f64,
    /// 平均绝对误差。
    pub mae: f64,
}

/// 留一语料交叉验证。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LocoReport {
    /// 逐语料结果。
    pub per_corpus: BTreeMap<String, CorpusLoco>,
    /// 所有留出预测合在一起的 Spearman。
    pub overall_spearman: f64,
    /// 逐语料 Spearman 的中位数。
    pub median_spearman: f64,
    /// 逐语料 Spearman 的均值。
    pub mean_spearman: f64,
}

/// 残差分位数（用于预测区间）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Residuals {
    /// 5% 分位。
    pub q05: f64,
    /// 50% 分位。
    pub q50: f64,
    /// 95% 分位。
    pub q95: f64,
}

/// 校准产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Calibration {
    /// schema 标识。
    pub schema: String,
    /// 创建时间。
    pub created_at: String,
    /// 全部特征名（固定 10 个）。
    pub feature_names: Vec<String>,
    /// 经共线性剪枝后实际入模的特征名（与权重一一对应）。
    pub active_features: Vec<String>,
    /// 入模特征的标准化参数。
    pub standardization: Vec<Standardizer>,
    /// 截距（原始空间）。
    pub intercept: f64,
    /// 标准化空间里的权重。
    pub weights: Vec<f64>,
    /// LOCO 残差分位数。
    pub residuals: Residuals,
    /// 实验矩阵的 seed 噪声 p90（NLL/token）。
    pub seed_spread_p90_nll: f64,
    /// 参与拟合的格子数。
    pub training_cells: usize,
    /// 样本内拟合质量。
    pub fit: FitStats,
    /// 留一语料交叉验证。
    pub loco: LocoReport,
}

/// 校准错误。
#[derive(Debug, thiserror::Error)]
pub enum CalibrateError {
    /// 样本不足。
    #[error("校准至少需要 3 个语料 / 6 个格子，当前 {0} 个格子")]
    NotEnough(usize),
    /// 特征维度不一致。
    #[error("特征维度 {got} != 期望 {want}")]
    Dim {
        /// 实际。
        got: usize,
        /// 期望。
        want: usize,
    },
    /// 线性系统奇异。
    #[error("岭回归法方程奇异（第 {0} 个主元过小）")]
    Singular(usize),
}

/// `atlas.calibration_request/1` 的 schema 标识。
pub const SCHEMA_CALIBRATION_REQUEST: &str = "atlas.calibration_request/1";

/// 一条实验 run 的增益（同 (model, corpus) 的多个 seed 由操作内部取均值）。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationRun {
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 该 run 的增益（nat/token）。
    pub gain_nll: f64,
}

/// 一个 (model, corpus) 格子的探针与画像。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationCell {
    /// 模型标识；必须与 `probe.model.id` 一致。
    pub model: String,
    /// 语料标识；必须与 `probe.corpus.id` / `profile.corpus_id` 一致。
    pub corpus: String,
    /// 该格子的 t=0 探针。
    pub probe: ProbeArtifact,
    /// 该格子的语料画像。
    pub profile: CorpusProfile,
}

/// 拟合校准的调用方参数（`atlas.calibration_request/1`）。
///
/// 与 CLI 同口径：同 (model, corpus) 的多个 seed run 取增益均值，目标用 bits/char；
/// 每个格子必须有 probe 与 profile，且两者与格子身份一致。至少 6 个格子才能拟合。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationRequest {
    /// 实验 run；按 (model, corpus) 分组取均值。
    pub runs: Vec<CalibrationRun>,
    /// 逐格子的探针与画像。
    pub cells: Vec<CalibrationCell>,
    /// 多种子增益散度的 p90（nat/token）；没有测量就不补 0。
    pub seed_spread_p90_nll: f64,
    /// 岭回归正则强度（标准化空间）；必须为正。
    pub lambda: f64,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

impl CalibrationRequest {
    /// 组装内核用的观测；缺格子、身份不一致、参数不合法一律拒收。
    pub fn observations(&self) -> Result<Vec<Observation>, String> {
        if self.lambda <= 0.0 || !self.lambda.is_finite() {
            return Err("lambda 必须是正的有限数".to_string());
        }
        if !self.seed_spread_p90_nll.is_finite() {
            return Err("seed_spread_p90_nll 必须是有限数".to_string());
        }
        let mut grouped: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
        for run in &self.runs {
            grouped
                .entry((run.model.clone(), run.corpus.clone()))
                .or_default()
                .push(run.gain_nll);
        }
        let mut observations = Vec::new();
        let mut missing = Vec::new();
        for ((model, corpus), gains) in &grouped {
            let cell = self
                .cells
                .iter()
                .find(|cell| &cell.model == model && &cell.corpus == corpus);
            let Some(cell) = cell else {
                missing.push(format!("{model}__{corpus}"));
                continue;
            };
            if cell.probe.model.id != *model
                || cell.probe.corpus.id != *corpus
                || cell.profile.model_id != *model
                || cell.profile.corpus_id != *corpus
                || cell
                    .profile
                    .fingerprint
                    .trim_start_matches("sha256:")
                    != cell
                        .probe
                        .corpus
                        .stream_sha256
                        .trim_start_matches("sha256:")
            {
                return Err(format!(
                    "格子 {model}__{corpus} 的 probe / profile 身份不一致"
                ));
            }
            let features = FeatureVector::from_measurements(&cell.probe, &cell.profile)
                .map_err(|e| e.to_string())?;
            let gain_nll = gains.iter().sum::<f64>() / gains.len() as f64;
            observations.push(Observation {
                model: model.clone(),
                corpus: corpus.clone(),
                features,
                target_bpc: gain_nll * cell.profile.split.tokens_per_char / std::f64::consts::LN_2,
            });
        }
        if !missing.is_empty() {
            return Err(format!(
                "缺 {} 个格子的 probe/profile：{}",
                missing.len(),
                missing.join(", ")
            ));
        }
        Ok(observations)
    }
}

/// 拟合一个校准产物。
///
/// `lambda` 固定在标准化空间（默认 0.1）；**不在 LOCO 上选 λ**，否则
/// 交叉验证本身被用于调参，报告的中位数会偏乐观。
pub fn fit(
    observations: &[Observation],
    seed_spread_p90_nll: f64,
    created_at: &str,
    lambda: f64,
) -> Result<Calibration, CalibrateError> {
    if observations.len() < 6 {
        return Err(CalibrateError::NotEnough(observations.len()));
    }
    let x: Vec<Vec<f64>> = observations.iter().map(|o| o.features.to_vec()).collect();
    let y: Vec<f64> = observations.iter().map(|o| o.target_bpc).collect();
    // 共线性剪枝：只看 X、不看 y；阈值固定，不在 LOCO 上调。
    let active = ridge::active_columns(&x);
    let (means, stds, intercept, weights) = ridge::ridge(&x, &y, &active, lambda)?;

    // 样本内诊断
    let preds: Vec<f64> = observations
        .iter()
        .map(|o| predict_with(&active, &means, &stds, intercept, &weights, &o.features))
        .collect::<Result<_, _>>()?;
    let ss_res: f64 = y.iter().zip(&preds).map(|(a, b)| (a - b).powi(2)).sum();
    let y_mean = stats::mean(&y);
    let ss_tot: f64 = y.iter().map(|v| (v - y_mean).powi(2)).sum();
    let r2 = if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };
    let mae = y
        .iter()
        .zip(&preds)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / y.len() as f64;
    let in_sample = stats::spearman(&preds, &y);

    let (loco_report, mut residuals) = loco::evaluate(observations, &x, &y, lambda)?;
    residuals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    Ok(Calibration {
        schema: SCHEMA_CALIBRATION.to_string(),
        created_at: created_at.to_string(),
        feature_names: FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
        active_features: active
            .iter()
            .map(|&j| FEATURE_NAMES[j].to_string())
            .collect(),
        standardization: means
            .iter()
            .zip(&stds)
            .map(|(mean, std)| Standardizer {
                mean: *mean,
                std: *std,
            })
            .collect(),
        intercept,
        weights,
        residuals: Residuals {
            q05: stats::quantile_sorted(&residuals, 0.05),
            q50: stats::quantile_sorted(&residuals, 0.50),
            q95: stats::quantile_sorted(&residuals, 0.95),
        },
        seed_spread_p90_nll,
        training_cells: observations.len(),
        fit: FitStats {
            r2,
            spearman: in_sample,
            mae,
        },
        loco: loco_report,
    })
}

#[cfg(test)]
mod tests;
