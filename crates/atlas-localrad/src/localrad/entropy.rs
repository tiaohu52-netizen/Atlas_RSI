//! Dudley 熵积分闭式与局部 vs 全局界差距。

use crate::LocalradError;

use super::enumeration::upper_incomplete_gamma_3_2;
use super::eval_scalar;

/// Dudley 熵积分 `ℓ2` 球闭式 `(C_D/√n)·3·B·X_max·√d·Γ(3/2, ln 3)`：数学定义唯一来源是
/// 公式 `learn_dudley_entropy_integral_l2_ball`（其中 `Γ(3/2, ln 3)` 由登记常数
/// `learn_gamma_3_2_log3` 给出），生产路径经求值器取值。
pub fn dudley_entropy_integral_l2_ball(
    c_d: f64,
    b: f64,
    x_max: f64,
    d: u32,
    n: u32,
) -> Result<f64, LocalradError> {
    if n == 0 || d == 0 {
        return Err(LocalradError::undetermined(
            "dudley_invalid: n 与 d 必须 ≥ 1",
        ));
    }
    if !(c_d > 0.0 && c_d.is_finite())
        || !(b > 0.0 && b.is_finite())
        || !(x_max > 0.0 && x_max.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "dudley_invalid: C_D={c_d}、B={b}、X_max={x_max} 必须为正有限"
        )));
    }
    eval_scalar(
        "learn_dudley_entropy_integral_l2_ball",
        &[
            atlas_formula::Value::Scalar(c_d),
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(d as f64),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// Dudley 熵积分（幂律覆盖 `N(ε) = (ε/ε0)^{−p}`）闭式
/// `(C_D/√n)·ε0·√p·Γ(3/2, ln(ε0/diam))`。
pub fn dudley_entropy_integral_power(
    c_d: f64,
    eps0: f64,
    p: f64,
    diam: f64,
    n: u32,
) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(c_d > 0.0 && c_d.is_finite())
        || !(eps0 > 0.0 && eps0.is_finite())
        || !(p > 0.0 && p.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "dudley_power_invalid: C_D={c_d}、eps0={eps0}、p={p} 必须为正有限"
        )));
    }
    if !(diam > 0.0 && diam <= eps0) {
        return Err(LocalradError::undetermined(format!(
            "dudley_power_invalid: diam={diam} 必须落在 (0, eps0={eps0}]"
        )));
    }
    let gamma = upper_incomplete_gamma_3_2((eps0 / diam).ln())?;
    Ok((c_d / (n as f64).sqrt()) * eps0 * p.sqrt() * gamma)
}

/// 局部 vs 全局差距 `c·sqrt(2/n)·(sqrt(ln(2N)) − sqrt(ln(2N_r)))`（L3 派生量）：
/// 数学定义唯一来源是公式 `learn_local_global_gap`，生产路径经求值器取值。
pub fn local_global_gap(c: f64, n: u32, n_total: u32, n_local: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if n_local == 0 || n_total < n_local {
        return Err(LocalradError::undetermined(format!(
            "gap_invalid: 需要 1 ≤ N_r ≤ N，收到 N_r={n_local}、N={n_total}"
        )));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_local_global_gap",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(n_total as f64),
            atlas_formula::Value::Scalar(n_local as f64),
        ],
    )
}

