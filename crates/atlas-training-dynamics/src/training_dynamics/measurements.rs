//! 训练动力学的测量读数：neural collapse 与谱摘要。
//!
//! 2026-12-05 W156 拆分：正文逐字节搬自 training_dynamics.rs（只移动，不重写）。

use super::*;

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
