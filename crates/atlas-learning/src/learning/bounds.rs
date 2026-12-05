//! 闭式界族：VC / Rademacher / PAC-Bayes / 稳定性 / Fano / Le Cam / NFL。
//!
//! 2026-12-05 W156 拆分：正文逐字节搬自 learning.rs（只移动，不重写）。
//! 数学定义仍由 formulas/learn.atlas 与 atlas_compute::eval_scalar 单源给出。

use super::*;

/// VC 一致收敛界 `ε_VC = sqrt((8/n)(d_VC(ln(2e·n/d_VC) + 1) + ln(4/δ)))`。
/// 数学定义唯一来源是公式 `learn_vc_bound`（`ln(2e·x)=ln(2x)+1` 已在公式内登记）。
pub fn vc_bound(n: u64, d_vc: u64, delta: f64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if d_vc == 0 {
        return Err(LearningError::missing("d_vc_zero: VC 维必须 ≥ 1"));
    }
    require_delta(delta)?;
    if d_vc > 2 * n {
        return Err(LearningError::undetermined(format!(
            "vc_dimension_exceeds_2n: d_vc={d_vc} > 2n={} ⇒ Sauer–Shelah 不适用",
            2 * n
        )));
    }
    let df = d_vc as f64;
    eval_scalar(
        "learn_vc_bound",
        &[
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(df),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// Massart 有限类 Rademacher 上界 `R_n(F) ≤ c·sqrt(2 ln(2N) / n)`（两尾联合界形式）。
///
/// **修正记录（2026-11-08，K83 接入时发现）**：原实现为 `c·sqrt(2 ln N/n)`，
/// 对一般有限类不是上界（`N=2, n=2`、`F={(1,1),(1,-1)}` 的精确值 `1.0` >
/// `sqrt(2 ln 2/2) = 0.8326`）。见 [`massart_two_sided_counterexample`]。
pub fn massart_rademacher_bound(
    num_hypotheses: u64,
    c: f64,
    n: u64,
) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if num_hypotheses == 0 {
        return Err(LearningError::missing(
            "num_hypotheses_zero: 有限类大小 N 必须 ≥ 1",
        ));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LearningError::missing(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    // 数学定义唯一来源是公式 learn_massart_rademacher_bound（两尾联合界 ln(2N) 形式，已修正）。
    eval_scalar(
        "learn_massart_rademacher_bound",
        &[
            atlas_formula::Value::Scalar(num_hypotheses as f64),
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// Massart 两尾形式的回归对照：`N=2, n=2`、`F={(1,1),(1,-1)}`、`c=1`。
///
/// 精确 Rademacher 复杂度 = 1.0（四个 σ 符号下 max 都是 1）；
/// `ln N` 形式给 0.8326（违反），`ln(2N)` 形式给 1.1774（成立）。
pub fn massart_two_sided_counterexample() -> (f64, f64, f64) {
    let exact = 1.0;
    let log_n = (2.0f64 * 2.0f64.ln() / 2.0).sqrt();
    let log_2n = (2.0f64 * (2.0 * 2.0f64).ln() / 2.0).sqrt();
    (exact, log_n, log_2n)
}

/// 范数 Rademacher 上界 `R_n(F) ≤ B·X_max/sqrt(n)`（Khintchine–Kahane）。
pub fn norm_rademacher_bound(b: f64, x_max: f64, n: u64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if !(b >= 0.0 && b.is_finite()) {
        return Err(LearningError::missing(format!(
            "b_invalid: 范数上界 B={b} 必须非负有限"
        )));
    }
    if !(x_max >= 0.0 && x_max.is_finite()) {
        return Err(LearningError::missing(format!(
            "x_max_invalid: 数据范数声明上界 X_max={x_max} 必须非负有限（不得用实测顶替）"
        )));
    }
    // 数学定义唯一来源是公式 learn_norm_rademacher_bound。
    eval_scalar(
        "learn_norm_rademacher_bound",
        &[
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// 标量高斯 KL 散度 `KL(Q‖P)`，`Q=N(μ,σ²)`、`P=N(μ0,σ0²)`。
///
/// 数学定义唯一来源是公式 `learn_kl_gaussian`。原手写 log 项 `(σ0²/σ²).sqrt().ln()`
/// 恒等于公式的 `0.5·log(σ0²/σ²)`（`ln√x = ½ln x`）——2026-11-12 修正的因子 2 在两侧一致，
/// 迁移经求值器取值，不改正确数学。
pub fn kl_gaussian(
    mu: f64,
    sigma2: f64,
    mu0: f64,
    sigma0_2: f64,
) -> Result<f64, LearningError> {
    if !(sigma2 > 0.0 && sigma2.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "sigma2_invalid: σ²={sigma2} 必须为正有限"
        )));
    }
    if !(sigma0_2 > 0.0 && sigma0_2.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "sigma0_2_invalid: σ0²={sigma0_2} 必须为正有限"
        )));
    }
    if !mu.is_finite() || !mu0.is_finite() {
        return Err(LearningError::missing("mu_invalid: μ/μ0 必须有限"));
    }
    eval_scalar(
        "learn_kl_gaussian",
        &[
            atlas_formula::Value::Scalar(mu),
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(mu0),
            atlas_formula::Value::Scalar(sigma0_2),
        ],
    )
}

/// PAC-Bayes 界 `sqrt((KL(Q‖P) + ln(2n/δ))/(2n))`：数学定义唯一来源是公式 `learn_pac_bayes_bound`。
pub fn pac_bayes_bound(n: u64, kl: f64, delta: f64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    require_delta(delta)?;
    if !(kl >= 0.0 && kl.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "kl_invalid: KL={kl} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_pac_bayes_bound",
        &[
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(kl),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// λ-正则 ERM 的一致稳定性系数 `β ≤ L²/(λn)`：数学定义唯一来源是公式 `learn_stability_beta`。
pub fn stability_beta(lipschitz: f64, lambda: f64, n: u64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if !(lipschitz >= 0.0 && lipschitz.is_finite()) {
        return Err(LearningError::missing(format!(
            "lipschitz_invalid: L={lipschitz} 必须非负有限"
        )));
    }
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "lambda_not_positive: λ={lambda} 必须为正有限（强凸参数）"
        )));
    }
    eval_scalar(
        "learn_stability_beta",
        &[
            atlas_formula::Value::Scalar(lipschitz),
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// 一致稳定性界 `R ≤ R_hat + 2β + (4nβ + L_max)·sqrt(ln(1/δ)/(2n))`。
/// 数学定义唯一来源是公式 `learn_stability_bound`（内部经 `learn_stability_beta` 单一给出）。
pub fn stability_bound(
    lipschitz: f64,
    lambda: f64,
    n: u64,
    l_max: f64,
    delta: f64,
) -> Result<f64, LearningError> {
    // 复用 stability_beta 对 L/λ/n 的输入校验；全界由公式单一给出，不在此手写组合。
    stability_beta(lipschitz, lambda, n)?;
    require_delta(delta)?;
    if !(l_max >= 0.0 && l_max.is_finite()) {
        return Err(LearningError::missing(format!(
            "l_max_invalid: 损失上界 L_max={l_max} 必须非负有限"
        )));
    }
    let nf = n as f64;
    eval_scalar(
        "learn_stability_bound",
        &[
            atlas_formula::Value::Scalar(lipschitz),
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(l_max),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// Fano 极小极大下界 `P_e ≥ 1 − (I(X;J) + 1)/ln M`：数学定义唯一来源是公式 `learn_fano_lower_bound`。
pub fn fano_lower_bound(num_hypotheses: u64, mutual_info: f64) -> Result<f64, LearningError> {
    if num_hypotheses < 2 {
        return Err(LearningError::missing(format!(
            "num_hypotheses_lt_2: M={num_hypotheses} < 2 ⇒ Fano 不适用"
        )));
    }
    if !(mutual_info >= 0.0 && mutual_info.is_finite()) {
        return Err(LearningError::missing(format!(
            "mutual_info_invalid: I={mutual_info} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_fano_lower_bound",
        &[
            atlas_formula::Value::Scalar(num_hypotheses as f64),
            atlas_formula::Value::Scalar(mutual_info),
        ],
    )
}

/// Le Cam 两点下界 `(1 − β_TV)/2`：数学定义唯一来源是公式 `learn_le_cam_lower_bound`。
pub fn le_cam_lower_bound(total_variation: f64) -> Result<f64, LearningError> {
    if !(0.0..=1.0).contains(&total_variation) {
        return Err(LearningError::undetermined(format!(
            "total_variation_out_of_range: β_TV={total_variation} 必须 ∈ [0,1]"
        )));
    }
    eval_scalar(
        "learn_le_cam_lower_bound",
        &[atlas_formula::Value::Scalar(total_variation)],
    )
}

/// No-free-lunch 平均误差（Wolpert 1996）：精确恒等式 `1/2`。
pub fn nfl_average_error() -> f64 {
    0.5
}

/// 分段线性网络 VC 维上界 `d_VC ≤ C·W·L·ln(W·L)`：数学定义唯一来源是公式 `learn_vc_dimension_upper_bound`。
pub fn vc_dimension_upper_bound(
    weights: u64,
    layers: u64,
    constant: f64,
) -> Result<f64, LearningError> {
    if weights == 0 {
        return Err(LearningError::missing("weights_zero: W 必须 ≥ 1"));
    }
    if layers == 0 {
        return Err(LearningError::missing("layers_zero: L 必须 ≥ 1"));
    }
    if !(constant > 0.0 && constant.is_finite()) {
        return Err(LearningError::missing(format!(
            "constant_invalid: 定理常数 C={constant} 必须为正有限（由定理声明，不是默认值）"
        )));
    }
    let wl = (weights as f64) * (layers as f64);
    if wl <= 1.0 {
        return Err(LearningError::undetermined(
            "weights_times_layers_le_1: W·L ≤ 1 ⇒ 上界无意义".to_string(),
        ));
    }
    eval_scalar(
        "learn_vc_dimension_upper_bound",
        &[
            atlas_formula::Value::Scalar(weights as f64),
            atlas_formula::Value::Scalar(layers as f64),
            atlas_formula::Value::Scalar(constant),
        ],
    )
}
