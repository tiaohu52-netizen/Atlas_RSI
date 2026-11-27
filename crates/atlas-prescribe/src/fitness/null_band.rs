//! 把多个匹配 null run 聚合为冻结的 `atlas.null_band/1`。
//!
//! 测量侧只负责逐 seed 训练与评测；聚合是非训练侧，放在 Rust。产物保留每条
//! 样本与协议，读者可以重算 mean/sd，也可以核对 band 与处理臂是否同预算。
//! 这里不生成 band 的读数，也不训练模型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::measure::{ArmMeasurement, FitnessMeasurement};
use super::types::{NullBand, NullBandArtifact, NullProtocol, NullSample, SCHEMA_NULL_BAND};

/// null 臂的口径声明；由调用方显式给出，不在代码里维护臂→算子表。
#[derive(Debug, Clone, PartialEq)]
pub struct NullArmMeta {
    /// 该对照臂对应的算子 id（可来自外部注册表）。
    pub operator: String,
    /// 随机内容口径，例如 `haar_random_orthogonal_lora_subspace`。
    pub content: String,
    /// 顶层来源标签。
    pub source: String,
    /// band 的来源标签。
    pub band_source: String,
}

/// `atlas.null_band_request/1` 的 schema 标识。
pub const SCHEMA_NULL_BAND_REQUEST: &str = "atlas.null_band_request/1";

/// 一个 null run：run 标识 + 逐臂测量。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NullBandRun {
    /// run 标识。
    pub run: String,
    /// 该 run 的逐臂测量。
    pub measurement: FitnessMeasurement,
}

/// 聚合 null band 的调用方参数（`atlas.null_band_request/1`）。
///
/// 与 CLI 同口径：臂名 + 臂口径（算子 / 随机内容 / 来源 / band 来源）+ 至少两个 run。
/// band 一旦落盘即冻结，后续 `prescribe.fitness --null-band` 只读它。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NullBandRequest {
    /// 匹配 null 的控制臂名。
    pub arm: String,
    /// 该对照臂对应的算子 id。
    pub operator: String,
    /// null 的随机内容口径。
    pub content: String,
    /// null 的顶层来源标签。
    pub source: String,
    /// null band 的来源标签。
    pub band_source: String,
    /// 参与聚合的 run；至少两个。
    pub runs: Vec<NullBandRun>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

impl NullBandRequest {
    /// 组装内核用的臂口径。
    pub fn meta(&self) -> NullArmMeta {
        NullArmMeta {
            operator: self.operator.clone(),
            content: self.content.clone(),
            source: self.source.clone(),
            band_source: self.band_source.clone(),
        }
    }
}

impl NullArmMeta {
    fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("operator", &self.operator),
            ("content", &self.content),
            ("source", &self.source),
            ("band_source", &self.band_source),
        ] {
            if value.trim().is_empty() {
                return Err(format!("null 臂口径缺 {name}"));
            }
        }
        Ok(())
    }
}

/// 聚合多个 null run；至少 2 个不重复 seed，预算必须完全一致。
pub fn aggregate(
    runs: &[(String, FitnessMeasurement)],
    arm: &str,
    meta: &NullArmMeta,
    created_at: &str,
) -> Result<NullBandArtifact, String> {
    meta.validate()?;
    if arm.trim().is_empty() {
        return Err("null 臂名不能为空".to_string());
    }
    if runs.len() < 2 {
        return Err(format!(
            "null band 至少需要 2 个 run（现有 {}）",
            runs.len()
        ));
    }

    let mut samples = Vec::with_capacity(runs.len());
    let mut seeds = Vec::with_capacity(runs.len());
    let mut baseline: Option<(u64, f64, Option<usize>)> = None;
    let mut model: Option<String> = None;
    let mut corpus: Option<String> = None;
    for (run, measurement) in runs {
        measurement.validate()?;
        match (&model, &corpus) {
            (None, None) => {
                model = Some(measurement.model.clone());
                corpus = Some(measurement.corpus.clone());
            }
            (Some(expected_model), Some(expected_corpus)) => {
                if &measurement.model != expected_model {
                    return Err(format!(
                        "run {run} 的模型 {} 与首条 {expected_model} 不同，不能聚合成同一 null band",
                        measurement.model
                    ));
                }
                if &measurement.corpus != expected_corpus {
                    return Err(format!(
                        "run {run} 的语料 {} 与首条 {expected_corpus} 不同，不能聚合成同一 null band",
                        measurement.corpus
                    ));
                }
            }
            _ => return Err("内部错误：model/corpus 基线不完整".to_string()),
        }
        let args = &measurement.args;
        let steps = args
            .steps
            .ok_or_else(|| format!("run {run} 缺 args.steps，无法核对预算"))?;
        let lr = args
            .lr
            .ok_or_else(|| format!("run {run} 缺 args.lr，无法核对预算"))?;
        let seed = args
            .seed
            .ok_or_else(|| format!("run {run} 缺 args.seed，无法标记 band 样本"))?;
        if !lr.is_finite() {
            return Err(format!("run {run} 的 lr 不是有限数"));
        }
        match baseline {
            None => baseline = Some((steps, lr, args.rank)),
            Some((expected_steps, expected_lr, expected_rank)) => {
                if steps != expected_steps {
                    return Err(format!(
                        "run {run} steps {steps} 与首条 {expected_steps} 不同"
                    ));
                }
                if (lr - expected_lr).abs() > 1e-12 {
                    return Err(format!("run {run} lr {lr} 与首条 {expected_lr} 不同"));
                }
                if args.rank != expected_rank {
                    return Err(format!(
                        "run {run} rank {:?} 与首条 {:?} 不同",
                        args.rank, expected_rank
                    ));
                }
            }
        }

        let arm_measurement: &ArmMeasurement = measurement.arm(arm)?;
        let delta = *arm_measurement
            .delta_ce
            .get("__overall__")
            .ok_or_else(|| format!("run {run} 的臂 {arm} 缺 delta_ce.__overall__"))?;
        if !delta.is_finite() {
            return Err(format!("run {run} 的 delta_ce 不是有限数"));
        }
        samples.push(NullSample {
            run: run.clone(),
            seed,
            delta_ce: delta,
        });
        seeds.push(seed);
    }

    let mut sorted_seeds = seeds.clone();
    sorted_seeds.sort_unstable();
    sorted_seeds.dedup();
    if sorted_seeds.len() != seeds.len() {
        return Err("null run 的 seed 有重复，无法构成独立样本".to_string());
    }

    let (steps, lr, rank) = baseline.expect("runs 非空");
    let n = samples.len();
    let mean = samples.iter().map(|sample| sample.delta_ce).sum::<f64>() / n as f64;
    let variance = samples
        .iter()
        .map(|sample| (sample.delta_ce - mean).powi(2))
        .sum::<f64>()
        / (n - 1) as f64;
    let sd = variance.sqrt();
    if !sd.is_finite() || sd <= 0.0 {
        return Err(format!("null band 方差为 0（sd={sd}），无法做 z 检验"));
    }

    Ok(NullBandArtifact {
        schema: SCHEMA_NULL_BAND.to_string(),
        control: meta.operator.clone(),
        source: meta.source.clone(),
        band: NullBand {
            mean,
            sd,
            n,
            source: meta.band_source.clone(),
            protocol: Some(NullProtocol {
                operator: meta.operator.clone(),
                model,
                corpus,
                steps,
                lr,
                rank,
                content: meta.content.clone(),
                seeds,
                independent_of_data: true,
                frozen_at: created_at.to_string(),
            }),
        },
        samples,
        created_at: created_at.to_string(),
    })
}

#[cfg(test)]
mod tests;
