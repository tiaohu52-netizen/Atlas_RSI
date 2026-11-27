//! 已测训练轨迹的只读动力学反映（X4 `atlas.training_dynamics/1`）。
//!
//! 对象是**一次训练运行的已测轨迹**（外部证据产物）：checkpoint 序列上的
//! train/test 指标、Hessian 顶特征值 λ_max、学习率 η、末层类均值等。本模块
//! **不执行训练**，不加载权重，不执行前向/反向，只消费已测轨迹做只读反映。
//!
//! # 硬边界
//!
//! - 只消费已测轨迹值；绝不训练 / 更新参数，绝不加载权重，绝不执行前向/反向；
//! - 每个阈值（τ、ε_band）、η、K、d 都是**显式输入**，不是常量；唯一的数值字面量
//!   是数学公式常数（如二次 GD 边界 `ηλ < 2` 的 `2` 与 ETF 的 `1/(K-1)`）；
//! - 输出恒含 `(status, reason?, reference?, uncertainty?, provenance)`；缺事实 ⇒
//!   `Missing`，不可识别 / 无参照 ⇒ `Undetermined`，网格错位 / 估计器不混 ⇒
//!   `Incomparable`，缺 L4/L5 实测后端 ⇒ `NeedsBackend`。
//!
//! # 与相邻组件的划界
//!
//! `optimizer.*` 消费**解析**二次模型预测（其 non_authorities 禁止把解析预测当实测轨迹）；
//! 本模块消费**实测**轨迹。`learning.*` 产解析泛化界；本模块产实测越阈时滞。
//! `process.*` 是通用过程认知；本模块是训练动力学专属估计量。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_TRAINING_DYNAMICS, SCHEMA_TRAINING_DYNAMICS_REQUEST};

/// 二次 GD 稳定边界的公式常数 `2`（`eta*lambda < 2`）。
pub const QUADRATIC_GD_BOUNDARY: f64 = 2.0;
/// 边界判定的浮点容差（临界报 `marginal`，不报 `stable`）。
pub const GD_BOUNDARY_TOLERANCE: f64 = 1e-12;
/// 类间散度退化阈值（低于此值视为 `Sigma_B` 奇异）。
pub const DEGENERATE_SIGMA_B: f64 = 1e-300;

const PROV: &str = "atlas.training_dynamics/1; source=measured_trajectory; effect=read";

// ---------------------------------------------------------------------------
// 状态与四元组元数据
// ---------------------------------------------------------------------------

/// 读数的诚实状态（ATLAS.md 状态纪律）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 四元组齐备，读数可用。
    Ready,
    /// 输入事实缺失。
    Missing,
    /// 数学不可识别 / 缺参照或界。
    Undetermined,
    /// 建边条件不满足（网格错位、估计器不混等）。
    Incomparable,
    /// 缺 L4/L5 实测后端。
    NeedsBackend,
}

impl Status {
    /// 协议字符串。
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Ready => "ready",
            Status::Missing => "missing",
            Status::Undetermined => "undetermined",
            Status::Incomparable => "incomparable",
            Status::NeedsBackend => "needs_backend",
        }
    }
}

/// 四元组元数据 + 状态。`reference` 是比较前提；`uncertainty` 是精度前提。
/// 缺则不宣称相应主张。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Meta {
    /// 诚实状态。
    pub status: Status,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 比较前提；缺则不宣称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 精度前提；缺则不宣称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<String>,
    /// 来源与级别。
    pub provenance: String,
}

impl Meta {
    fn ready(reference: &str, provenance: &str) -> Self {
        Meta {
            status: Status::Ready,
            reason: None,
            reference: Some(reference.into()),
            uncertainty: None,
            provenance: provenance.into(),
        }
    }

    fn degraded(status: Status, reason: &str, provenance: &str) -> Self {
        Meta {
            status,
            reason: Some(reason.into()),
            reference: None,
            uncertainty: None,
            provenance: provenance.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// (1) grokking lag: first-threshold-crossing time difference (read-only).
// ---------------------------------------------------------------------------

/// grokking 时滞读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GrokLag {
    /// 四元组元数据 + 状态。
    pub meta: Meta,
    /// 训练轨迹首次越过 `tau_train` 的步号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_train: Option<usize>,
    /// 测试轨迹首次越过 `tau_test` 的步号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_test: Option<usize>,
    /// 时滞 `t_test - t_train`（步数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<i64>,
}

fn first_crossing(values: &[f64], tau: f64) -> Option<usize> {
    values.iter().position(|&v| v >= tau)
}

/// `test = None` ⇒ Missing；一条永不越阈的曲线 ⇒ Undetermined（`lag = None`，
/// **不是** 0 / 无穷）；步网格错位 ⇒ Incomparable。
pub fn grok_lag(train: &[f64], test: Option<&[f64]>, tau_train: f64, tau_test: f64) -> GrokLag {
    let test = match test {
        None => {
            return GrokLag {
                meta: Meta::degraded(Status::Missing, "test_metric absent", PROV),
                t_train: None,
                t_test: None,
                lag: None,
            }
        }
        Some(t) => t,
    };
    if train.len() != test.len() {
        return GrokLag {
            meta: Meta::degraded(Status::Incomparable, "step grid mismatch", PROV),
            t_train: None,
            t_test: None,
            lag: None,
        };
    }
    let tt = first_crossing(train, tau_train);
    let te = first_crossing(test, tau_test);
    let (status, reason, lag) = match (tt, te) {
        (None, _) => (Status::Undetermined, "train never crosses tau_train", None),
        (_, None) => (
            Status::Undetermined,
            "test never crosses tau_test (no generalization event)",
            None,
        ),
        (Some(a), Some(b)) => (Status::Ready, "", Some(b as i64 - a as i64)),
    };
    let mut meta = Meta::ready("explicit tau_train/tau_test thresholds", PROV);
    if status != Status::Ready {
        meta = Meta::degraded(status, reason, PROV);
    }
    GrokLag {
        meta,
        t_train: tt,
        t_test: te,
        lag,
    }
}

// ---------------------------------------------------------------------------
// (2) stability track: lambda_max(t) relative to the quadratic reference 2/eta.
// ---------------------------------------------------------------------------

/// 稳定轨迹读数（描述性位置，不做机制宣称）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StabilityTrack {
    /// 四元组元数据 + 状态。
    pub meta: Meta,
    /// 越阈步占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frac_above: Option<f64>,
    /// 参照带内步占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frac_near: Option<f64>,
    /// 最大比值 `max lambda_max / (2/eta)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ratio: Option<f64>,
}

/// 只做描述性定位。`ratio = lambda_max / (2/eta) = eta*lambda_max/2`。
/// 空锐度轨迹 ⇒ Missing（只有 loss 不能判 EoS）；η 网格错位 ⇒ Incomparable。
/// **不宣称机制**；loss 下降单独不是 EoS 证据。
pub fn stability_track(lambda_max: &[f64], eta: &[f64], eps_band: f64) -> StabilityTrack {
    if lambda_max.is_empty() {
        return StabilityTrack {
            meta: Meta::degraded(
                Status::Missing,
                "no sharpness trajectory (loss-only => undetermined for EoS)",
                PROV,
            ),
            frac_above: None,
            frac_near: None,
            max_ratio: None,
        };
    }
    if lambda_max.len() != eta.len() {
        return StabilityTrack {
            meta: Meta::degraded(Status::Incomparable, "eta grid mismatch", PROV),
            frac_above: None,
            frac_near: None,
            max_ratio: None,
        };
    }
    let mut above = 0usize;
    let mut near = 0usize;
    let mut max_ratio = f64::NEG_INFINITY;
    for (&lam, &e) in lambda_max.iter().zip(eta) {
        if e <= 0.0 || !e.is_finite() || !lam.is_finite() {
            return StabilityTrack {
                meta: Meta::degraded(
                    Status::Undetermined,
                    "non-positive/non-finite eta or lambda",
                    PROV,
                ),
                frac_above: None,
                frac_near: None,
                max_ratio: None,
            };
        }
        let ratio = lam * e / QUADRATIC_GD_BOUNDARY; // 参照 2/eta 是公式，不是调出来的阈值
        if ratio > 1.0 + eps_band {
            above += 1;
        }
        if (ratio - 1.0).abs() <= eps_band {
            near += 1;
        }
        if ratio > max_ratio {
            max_ratio = ratio;
        }
    }
    let n = lambda_max.len() as f64;
    StabilityTrack {
        meta: Meta::ready("quadratic GD boundary 2/eta (analytic reference)", PROV),
        frac_above: Some(above as f64 / n),
        frac_near: Some(near as f64 / n),
        max_ratio: Some(max_ratio),
    }
}

/// 计算已测 loss 轨迹中相邻上升的次数。仅作为描述性诊断与 stability 并列；
/// loss 行为单独永远不是 EoS 裁定。
pub fn loss_increase_count(loss: &[f64]) -> Option<usize> {
    if loss.len() < 2 || loss.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(loss.windows(2).filter(|w| w[1] > w[0]).count())
}

/// 单模乘积 `s = eta*lambda` 的闭式二次 GD 裁定。`s < 2` stable，`s == 2` marginal
/// （`|1-s| = 1`），`s > 2` unstable。边界报 `marginal`，**绝不**报 `stable`
/// （浮点临界纪律）。
pub fn gd_verdict(eta_lambda: f64) -> &'static str {
    if (eta_lambda - QUADRATIC_GD_BOUNDARY).abs() < GD_BOUNDARY_TOLERANCE {
        "marginal"
    } else if eta_lambda < QUADRATIC_GD_BOUNDARY {
        "stable"
    } else {
        "unstable"
    }
}

// ---------------------------------------------------------------------------
// (3) neural collapse: trace-ratio proxy + NC2 (simplex ETF Gram). Papyan 的
// exact NC1 需要完整类内协方差矩阵，仅由类均值 + trace 不可识别。
// ---------------------------------------------------------------------------

/// neural collapse 几何读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Collapse {
    /// 四元组元数据 + 状态。
    pub meta: Meta,
    /// trace-ratio 代理 `Tr(Sigma_W)/Tr(Sigma_B)`（**不是** Papyan NC1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nc1_trace_ratio: Option<f64>,
    /// 归一化 Gram 与 simplex ETF 目标之间的相对 Frobenius 误差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nc2_err: Option<f64>,
    /// 两两夹角相对 `cos theta = -1/(K-1)` 的最大偏差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cos_dev: Option<f64>,
}

/// 聚合几何：`class_means`（K x d），`within_cov_trace = tr(Sigma_W)`。
/// 输出的标量是 **trace-ratio 代理**，不是 Papyan 的 NC1
/// `Tr(Sigma_W Sigma_B^dagger)/K`；后者需要完整类内协方差矩阵，仅类均值 + trace
/// 不可识别。`d < K-1` ⇒ ETF 不可嵌入 ⇒ Undetermined；`Sigma_B` 退化或中心化
/// 类均值零范数 ⇒ Undetermined（不除 0）。K、d 从输入读出。
pub fn collapse(class_means: &[Vec<f64>], within_cov_trace: f64) -> Collapse {
    let k = class_means.len();
    if k < 2 {
        return Collapse {
            meta: Meta::degraded(Status::Undetermined, "K<2: no between-class geometry", PROV),
            nc1_trace_ratio: None,
            nc2_err: None,
            max_cos_dev: None,
        };
    }
    let d = class_means[0].len();
    if class_means.iter().any(|r| r.len() != d) {
        return Collapse {
            meta: Meta::degraded(Status::Incomparable, "ragged class means", PROV),
            nc1_trace_ratio: None,
            nc2_err: None,
            max_cos_dev: None,
        };
    }
    if d < k - 1 {
        return Collapse {
            meta: Meta::degraded(
                Status::Undetermined,
                "d < K-1: simplex ETF not embeddable",
                PROV,
            ),
            nc1_trace_ratio: None,
            nc2_err: None,
            max_cos_dev: None,
        };
    }
    let mut gmean = vec![0.0; d];
    for row in class_means {
        for j in 0..d {
            gmean[j] += row[j] / k as f64;
        }
    }
    let centered: Vec<Vec<f64>> = class_means
        .iter()
        .map(|row| row.iter().zip(&gmean).map(|(a, b)| a - b).collect())
        .collect();
    let sb: f64 = centered
        .iter()
        .map(|r| r.iter().map(|x| x * x).sum::<f64>())
        .sum::<f64>()
        / k as f64;
    if sb <= DEGENERATE_SIGMA_B {
        return Collapse {
            meta: Meta::degraded(
                Status::Undetermined,
                "Sigma_B degenerate (class means coincide)",
                PROV,
            ),
            nc1_trace_ratio: None,
            nc2_err: None,
            max_cos_dev: None,
        };
    }
    let nc1 = within_cov_trace / sb;
    let norms: Vec<f64> = centered
        .iter()
        .map(|r| r.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    if norms.iter().any(|&n| n <= DEGENERATE_SIGMA_B) {
        return Collapse {
            meta: Meta::degraded(
                Status::Undetermined,
                "a centered class mean has zero norm",
                PROV,
            ),
            nc1_trace_ratio: Some(nc1),
            nc2_err: None,
            max_cos_dev: None,
        };
    }
    let target_cos = -1.0 / (k as f64 - 1.0);
    let scale = k as f64 / (k as f64 - 1.0);
    let mut err_sq = 0.0;
    let mut target_sq = 0.0;
    let mut max_dev = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let dot: f64 = centered[i]
                .iter()
                .zip(&centered[j])
                .map(|(a, b)| a * b)
                .sum();
            let ghat = dot / (norms[i] * norms[j]);
            let getf = if i == j {
                scale * (1.0 - 1.0 / k as f64)
            } else {
                -scale / k as f64
            };
            err_sq += (ghat - getf) * (ghat - getf);
            target_sq += getf * getf;
            if i < j {
                max_dev = max_dev.max((ghat - target_cos).abs());
            }
        }
    }
    let nc2_err = (err_sq / target_sq).sqrt();
    Collapse {
        meta: Meta::ready("simplex ETF Gram (closed-form reference)", PROV),
        nc1_trace_ratio: Some(nc1),
        nc2_err: Some(nc2_err),
        max_cos_dev: Some(max_dev),
    }
}

// ---------------------------------------------------------------------------
// (4) Hessian spectral summary over checkpoints (top-eigenvalue trajectory).
// ---------------------------------------------------------------------------

/// Hessian 谱摘要读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpectralSummary {
    /// 四元组元数据 + 状态。
    pub meta: Meta,
    /// 末 checkpoint 的顶特征值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_top_last: Option<f64>,
    /// 顶特征值轨迹的最大值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_top_max: Option<f64>,
    /// 谱漂移 `last - first`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
}

/// `estimator` 是声明的元数据（如 `"fd_power"` / `"exact_eig"`）；跨 checkpoint
/// 混用估计器是 Incomparable（ATLAS.md estimator 纪律）。空 ⇒ Missing；未声明估计器
/// ⇒ Undetermined（精度主张不可成立）。
pub fn spectral_summary(lambda_top: &[f64], estimator: &str) -> SpectralSummary {
    if estimator.is_empty() {
        return SpectralSummary {
            meta: Meta::degraded(
                Status::Undetermined,
                "estimator undeclared (precision claim impossible)",
                PROV,
            ),
            lambda_top_last: None,
            lambda_top_max: None,
            drift: None,
        };
    }
    if lambda_top.is_empty() {
        return SpectralSummary {
            meta: Meta::degraded(Status::Missing, "no spectrum trajectory", PROV),
            lambda_top_last: None,
            lambda_top_max: None,
            drift: None,
        };
    }
    if lambda_top.iter().any(|x| !x.is_finite()) {
        return SpectralSummary {
            meta: Meta::degraded(Status::Undetermined, "non-finite eigenvalue", PROV),
            lambda_top_last: None,
            lambda_top_max: None,
            drift: None,
        };
    }
    let first = lambda_top[0];
    let last = lambda_top[lambda_top.len() - 1];
    let max = lambda_top
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut meta = Meta::ready(
        "declared estimator; no external reference => missing",
        PROV,
    );
    meta.reference = None; // 单次运行的谱尚无比较参照
    meta.uncertainty = Some(format!(
        "estimator={estimator}; bound undeclared => undetermined precision"
    ));
    SpectralSummary {
        meta,
        lambda_top_last: Some(last),
        lambda_top_max: Some(max),
        drift: Some(last - first),
    }
}

// ---------------------------------------------------------------------------
// 请求与读数（serde + JsonSchema 端口）
// ---------------------------------------------------------------------------

/// 训练动力学请求（输入端口 `atlas.training_dynamics_request/1`）。
///
/// 四个 operation 共用一份请求 schema；`operation` 选择估计量，其余字段按估计量
/// 需要填写。所有阈值、η、K、d 均为显式输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrainingDynamicsRequest {
    /// 选择的估计量：`grok_lag` / `stability_track` / `collapse` / `spectral_summary`。
    #[serde(default)]
    pub operation: String,
    /// `grok_lag`：训练指标轨迹（与 test 同网格）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train: Option<Vec<f64>>,
    /// `grok_lag`：测试指标轨迹；缺 ⇒ `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test: Option<Vec<f64>>,
    /// `grok_lag`：训练阈值 `tau_train`（显式输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_train: Option<f64>,
    /// `grok_lag`：测试阈值 `tau_test`（显式输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_test: Option<f64>,
    /// `stability_track`：逐步 Hessian 顶特征值 `lambda_max[t]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_max: Option<Vec<f64>>,
    /// `stability_track`：逐步学习率 `eta[t]`（与 `lambda_max` 同网格）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<Vec<f64>>,
    /// `stability_track`：参照带半宽 `eps_band`（显式输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_band: Option<f64>,
    /// `stability_track` 描述性诊断：loss 轨迹（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<Vec<f64>>,
    /// `collapse`：K x d 类均值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_means: Option<Vec<Vec<f64>>>,
    /// `collapse`：类内协方差迹 `tr(Sigma_W)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within_cov_trace: Option<f64>,
    /// `spectral_summary`：顶特征值轨迹。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_top: Option<Vec<f64>>,
    /// `spectral_summary`：估计器声明（如 `"fd_power"` / `"exact_eig"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<String>,
}

/// 训练动力学读数（产物 `atlas.training_dynamics/1`）。
///
/// 恒含四元组 `(status, reason?, reference?, uncertainty?, provenance)`；
/// 值字段按 operation 填充，未适用的字段为 `None`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrainingDynamics {
    /// 产物 schema 标识。
    pub schema: String,
    /// 实际求值的估计量。
    pub operation: String,
    /// 诚实状态。
    pub status: Status,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 比较前提；缺则不宣称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 精度前提；缺则不宣称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<String>,
    /// 来源与级别。
    pub provenance: String,
    /// `grok_lag`：训练首次越阈步号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_train: Option<usize>,
    /// `grok_lag`：测试首次越阈步号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_test: Option<usize>,
    /// `grok_lag`：时滞 `t_test - t_train`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag: Option<i64>,
    /// `stability_track`：越阈步占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frac_above: Option<f64>,
    /// `stability_track`：参照带内步占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frac_near: Option<f64>,
    /// `stability_track`：最大比值 `max lambda_max / (2/eta)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ratio: Option<f64>,
    /// `stability_track`：loss 相邻上升次数（描述性诊断）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_increases: Option<usize>,
    /// `stability_track`：由 `max_ratio` 推出的二次 GD 裁定（stable/marginal/unstable）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gd_verdict: Option<String>,
    /// `collapse`：trace-ratio 代理（不是 Papyan NC1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nc1_trace_ratio: Option<f64>,
    /// `collapse`：simplex ETF 相对误差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nc2_err: Option<f64>,
    /// `collapse`：两两夹角最大偏差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cos_dev: Option<f64>,
    /// `spectral_summary`：末 checkpoint 顶特征值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_top_last: Option<f64>,
    /// `spectral_summary`：顶特征值最大值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_top_max: Option<f64>,
    /// `spectral_summary`：谱漂移 `last - first`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
}

impl TrainingDynamics {
    /// 从元数据构造读数，值字段全部留空。
    fn from_meta(operation: &str, meta: &Meta) -> Self {
        TrainingDynamics {
            schema: SCHEMA_TRAINING_DYNAMICS.into(),
            operation: operation.into(),
            status: meta.status,
            reason: meta.reason.clone(),
            reference: meta.reference.clone(),
            uncertainty: meta.uncertainty.clone(),
            provenance: meta.provenance.clone(),
            t_train: None,
            t_test: None,
            lag: None,
            frac_above: None,
            frac_near: None,
            max_ratio: None,
            loss_increases: None,
            gd_verdict: None,
            nc1_trace_ratio: None,
            nc2_err: None,
            max_cos_dev: None,
            lambda_top_last: None,
            lambda_top_max: None,
            drift: None,
        }
    }
}

/// 求值失败：三态，携带原因。仅用于结构性的请求问题（未知 operation、缺必需字段），
/// 估计量自身的降级状态走 [`TrainingDynamics::status`]。
#[derive(Debug, Clone, PartialEq)]
pub enum TrainingDynamicsError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 未知 operation。
    Undetermined(String),
    /// 需要 L4/L5 实测后端。
    NeedsBackend(String),
}

impl TrainingDynamicsError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        TrainingDynamicsError::Missing(reason.into())
    }

    /// 数学不适用 / 未知 operation。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        TrainingDynamicsError::Undetermined(reason.into())
    }

    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        TrainingDynamicsError::NeedsBackend(reason.into())
    }

    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            TrainingDynamicsError::Missing(reason)
            | TrainingDynamicsError::Undetermined(reason)
            | TrainingDynamicsError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求端口自报的载荷标识。
pub fn training_dynamics_request_schema() -> &'static str {
    SCHEMA_TRAINING_DYNAMICS_REQUEST
}

/// 产物端口自报的载荷标识。
pub fn training_dynamics_schema() -> &'static str {
    SCHEMA_TRAINING_DYNAMICS
}

// ---------------------------------------------------------------------------
// 求值入口
// ---------------------------------------------------------------------------

/// 读取请求中的必需字段；缺失 ⇒ `Missing`。
fn require<'a, T>(
    value: &'a Option<T>,
    field: &str,
) -> Result<&'a T, TrainingDynamicsError> {
    value.as_ref().ok_or_else(|| {
        TrainingDynamicsError::missing(format!(
            "{field}_missing: 请求缺少 {field}（该 operation 必需）"
        ))
    })
}

/// `grok_lag`：需要 `train` / `tau_train` / `tau_test`；`test` 可选（缺 ⇒ `missing`）。
fn evaluate_grok_lag(
    request: &TrainingDynamicsRequest,
) -> Result<TrainingDynamics, TrainingDynamicsError> {
    let train = require(&request.train, "train")?;
    let tau_train = request.tau_train.ok_or_else(|| {
        TrainingDynamicsError::missing("tau_train_missing: grok_lag 需要显式 tau_train")
    })?;
    let tau_test = request.tau_test.ok_or_else(|| {
        TrainingDynamicsError::missing("tau_test_missing: grok_lag 需要显式 tau_test")
    })?;
    let result = grok_lag(train, request.test.as_deref(), tau_train, tau_test);
    let mut reading = TrainingDynamics::from_meta("grok_lag", &result.meta);
    reading.t_train = result.t_train;
    reading.t_test = result.t_test;
    reading.lag = result.lag;
    Ok(reading)
}

/// `stability_track`：需要 `lambda_max` / `eta` / `eps_band`；`loss` 可选（描述性）。
fn evaluate_stability_track(
    request: &TrainingDynamicsRequest,
) -> Result<TrainingDynamics, TrainingDynamicsError> {
    let lambda_max = require(&request.lambda_max, "lambda_max")?;
    let eta = require(&request.eta, "eta")?;
    let eps_band = request.eps_band.ok_or_else(|| {
        TrainingDynamicsError::missing("eps_band_missing: stability_track 需要显式 eps_band")
    })?;
    let result = stability_track(lambda_max, eta, eps_band);
    let mut reading = TrainingDynamics::from_meta("stability_track", &result.meta);
    reading.frac_above = result.frac_above;
    reading.frac_near = result.frac_near;
    reading.max_ratio = result.max_ratio;
    reading.loss_increases = request.loss.as_deref().and_then(loss_increase_count);
    // 由最大比值推出二次 GD 裁定：eta*lambda = 2*max_ratio。
    reading.gd_verdict = result
        .max_ratio
        .map(|ratio| gd_verdict(QUADRATIC_GD_BOUNDARY * ratio).to_string());
    Ok(reading)
}

/// `collapse`：需要 `class_means` / `within_cov_trace`。
fn evaluate_collapse(
    request: &TrainingDynamicsRequest,
) -> Result<TrainingDynamics, TrainingDynamicsError> {
    let class_means = require(&request.class_means, "class_means")?;
    let within_cov_trace = request.within_cov_trace.ok_or_else(|| {
        TrainingDynamicsError::missing(
            "within_cov_trace_missing: collapse 需要显式 within_cov_trace",
        )
    })?;
    let result = collapse(class_means, within_cov_trace);
    let mut reading = TrainingDynamics::from_meta("collapse", &result.meta);
    reading.nc1_trace_ratio = result.nc1_trace_ratio;
    reading.nc2_err = result.nc2_err;
    reading.max_cos_dev = result.max_cos_dev;
    Ok(reading)
}

/// `spectral_summary`：需要 `lambda_top`；`estimator` 缺省为空串 ⇒ `undetermined`。
fn evaluate_spectral_summary(
    request: &TrainingDynamicsRequest,
) -> Result<TrainingDynamics, TrainingDynamicsError> {
    let lambda_top = require(&request.lambda_top, "lambda_top")?;
    let estimator = request.estimator.clone().unwrap_or_default();
    let result = spectral_summary(lambda_top, &estimator);
    let mut reading = TrainingDynamics::from_meta("spectral_summary", &result.meta);
    reading.lambda_top_last = result.lambda_top_last;
    reading.lambda_top_max = result.lambda_top_max;
    reading.drift = result.drift;
    Ok(reading)
}

/// 由请求产出训练动力学读数。未知 operation / 缺必需字段 ⇒ `Err`；
/// 估计量自身的降级状态（missing/undetermined/incomparable/needs_backend）走读数。
pub fn evaluate_training_dynamics(
    request: &TrainingDynamicsRequest,
) -> Result<TrainingDynamics, TrainingDynamicsError> {
    match request.operation.as_str() {
        "grok_lag" => evaluate_grok_lag(request),
        "stability_track" => evaluate_stability_track(request),
        "collapse" => evaluate_collapse(request),
        "spectral_summary" => evaluate_spectral_summary(request),
        "" => Err(TrainingDynamicsError::missing(
            "operation_missing: 请求未声明 operation",
        )),
        other => Err(TrainingDynamicsError::undetermined(format!(
            "unknown_operation: {other:?} 不在四个已声明 operation 中"
        ))),
    }
}
