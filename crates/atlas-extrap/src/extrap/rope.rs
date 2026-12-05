//! RoPE 基频率、PI / NTK / YaRN 逐频率拉伸与可判别性（含零模型负结果）。

use crate::ExtrapError;

use super::eval_scalar;

/// RoPE 基角频率 `θ_j = b^{−2j/d}`，`j = 0..d/2−1`。
pub fn rope_thetas(b: f64, d: u32) -> Result<Vec<f64>, ExtrapError> {
    if d == 0 || d % 2 != 0 {
        return Err(ExtrapError::undetermined(format!(
            "rope_dim_odd: d={d} 必须是正偶数"
        )));
    }
    if !(b > 0.0 && b != 1.0 && b.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "degenerate_spectrum: b={b} 必须为正且 ≠ 1"
        )));
    }
    let pairs = d / 2;
    Ok((0..pairs)
        .map(|j| b.powf(-2.0 * j as f64 / d as f64))
        .collect())
}

/// 波长 `λ_j = 2π/θ_j`。
pub fn rope_wavelengths(thetas: &[f64]) -> Vec<f64> {
    thetas.iter().map(|theta| 2.0 * std::f64::consts::PI / theta).collect()
}

/// PI 拉伸 `θ'_j = θ_j / s`。
pub fn pi_thetas(thetas: &[f64], scale: f64) -> Result<Vec<f64>, ExtrapError> {
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    Ok(thetas.iter().map(|theta| theta / scale).collect())
}

/// NTK-aware 拉伸 `θ'_j = θ_j·s^{−2j/(d−2)}`。
pub fn ntk_thetas(thetas: &[f64], d: u32, scale: f64) -> Result<Vec<f64>, ExtrapError> {
    if d <= 2 {
        return Err(ExtrapError::undetermined(format!(
            "ntk_requires_d_gt_2: d={d} ≤ 2"
        )));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    Ok(thetas
        .iter()
        .enumerate()
        .map(|(j, theta)| theta * scale.powf(-2.0 * j as f64 / (d - 2) as f64))
        .collect())
}

/// YaRN 拉伸 `θ'_j = θ_j·[(1−γ_j)/s + γ_j]`，`γ_j = ramp(L_train/λ_j; β_slow, β_fast)`。
pub fn yarn_thetas(
    thetas: &[f64],
    wavelengths: &[f64],
    scale: f64,
    l_train: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Result<Vec<f64>, ExtrapError> {
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    if !(beta_fast > beta_slow) {
        return Err(ExtrapError::undetermined(format!(
            "beta_order: β_fast={beta_fast} 必须 > β_slow={beta_slow}"
        )));
    }
    if !(l_train > 0.0) {
        return Err(ExtrapError::missing(
            "l_train: YaRN 需要训练长度（ramp 的自变量）",
        ));
    }
    Ok(thetas
        .iter()
        .zip(wavelengths.iter())
        .map(|(theta, lambda)| {
            let x = l_train / lambda;
            let gamma = ((x - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0);
            theta * ((1.0 - gamma) / scale + gamma)
        })
        .collect())
}

/// 初始可判别性斜率 `S = sqrt(Σ θ_j²)`。
pub fn initial_slope(thetas: &[f64]) -> f64 {
    thetas.iter().map(|theta| theta * theta).sum::<f64>().sqrt()
}

/// 成对可判别性 `d(Δ) = 2·sqrt(Σ sin²(θ_jΔ/2))`。
pub fn discriminability(thetas: &[f64], delta: f64) -> f64 {
    let sum: f64 = thetas
        .iter()
        .map(|theta| (theta * delta / 2.0).sin().powi(2))
        .sum();
    2.0 * sum.sqrt()
}

/// 零模型分数方差 `Var(q·R(Δ)k) = d·σ⁴`（**与 Δ 无关**，负结果）。
///
/// 数学定义唯一来源是公式 `arch_logit_variance_unscaled`（K3 已登记的同一个闭式 `d·σ⁴`，
/// 公式库全局唯一；本 crate 不再抄一份算式，也不重复登记第二条同义公式）。
pub fn zero_model_score_variance(d: f64, sigma2: f64) -> Result<f64, ExtrapError> {
    if d < 0.0 || sigma2 < 0.0 {
        return Err(ExtrapError::undetermined(
            "variance_invalid: d 与 σ² 必须非负",
        ));
    }
    eval_scalar(
        "arch_logit_variance_unscaled",
        &[
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(d),
        ],
    )
}

