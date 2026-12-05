//! Bernstein 谓词、快速率界、sub-root 不动点与集中不等式。

use crate::LocalradError;

use super::eval_scalar;

/// Bernstein 条件谓词 `Pf² ≤ K·(Pf)^{2−β}`（纯算术判定）。
pub fn bernstein_condition(pf: f64, pf2: f64, k: f64, beta: f64) -> Result<bool, LocalradError> {
    if !(beta > 0.0 && beta <= 1.0) {
        return Err(LocalradError::undetermined(format!(
            "beta_out_of_range: β={beta} 不在 (0,1]"
        )));
    }
    if !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "k_not_positive: K={k} 必须为正"
        )));
    }
    if !(pf >= 0.0 && pf.is_finite()) || !(pf2 >= 0.0 && pf2.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "pf_invalid: Pf={pf}、Pf²={pf2} 必须非负有限"
        )));
    }
    if pf == 0.0 {
        return Ok(pf2 == 0.0);
    }
    Ok(pf2 <= k * pf.powf(2.0 - beta))
}

/// 快速率界 `C_β·K^{1/(2−β)}·(ln(1/δ)/n)^{1/(2−β)}`。
///
/// 指数 `1/(2−β)` 的数学定义唯一来源是公式 `learn_fast_rate_exponent`，经求值器取值。
/// 界本身含**变量指数**，公式语言的 `pow` 只接受数字字面量指数，因此两次 `powf` 与
/// 乘法仍落在 Rust（`formulas/localrad.atlas` 文件头具名登记为未登记项，不冒充已登记）。
pub fn fast_rate_bound(
    n: u32,
    delta: f64,
    beta: f64,
    k: f64,
    c_beta: f64,
) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(LocalradError::undetermined(format!(
            "delta_out_of_range: δ={delta} 不在 (0,1)"
        )));
    }
    if !(beta > 0.0 && beta <= 1.0) {
        return Err(LocalradError::undetermined(format!(
            "beta_out_of_range: β={beta} 不在 (0,1]"
        )));
    }
    if !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "k_not_positive: K={k} 必须为正"
        )));
    }
    if !(c_beta > 0.0 && c_beta.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_beta_not_positive: C_β={c_beta} 必须为正"
        )));
    }
    let exponent = eval_scalar(
        "learn_fast_rate_exponent",
        &[atlas_formula::Value::Scalar(beta)],
    )?;
    Ok(c_beta * k.powf(exponent) * ((1.0 / delta).ln() / n as f64).powf(exponent))
}

/// `β=1` sub-root 不动点 `r* = c²·K·ln(1/δ)/n`：数学定义唯一来源是公式
/// `learn_subroot_fixed_point`，生产路径经求值器取值。
pub fn subroot_fixed_point(c: f64, k: f64, n: u32, delta: f64) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(LocalradError::undetermined(format!(
            "delta_out_of_range: δ={delta} 不在 (0,1)"
        )));
    }
    if !(c >= 0.0 && c.is_finite()) || !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "subroot_invalid: c={c}、K={k} 必须非负 / 为正"
        )));
    }
    eval_scalar(
        "learn_subroot_fixed_point",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(k),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// McDiarmid 集中界 `2·exp(−t²/(2nc²))`：数学定义唯一来源是公式 `learn_mcdiarmid_bound`，
/// 生产路径经求值器取值（小 `t` 下界会空泛 >1，由调用方标 `vacuous`）。
pub fn mcdiarmid_bound(n: u32, c: f64, t: f64) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(c > 0.0 && c.is_finite()) || !(t > 0.0 && t.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "mcdiarmid_invalid: c={c}、t={t} 必须为正有限"
        )));
    }
    eval_scalar(
        "learn_mcdiarmid_bound",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(t),
        ],
    )
}

/// Talagrand 型集中界 `exp(−t²/(2(v + c_T·t)))`：数学定义唯一来源是公式
/// `learn_talagrand_bound`，生产路径经求值器取值。
pub fn talagrand_bound(t: f64, v: f64, c_t: f64) -> Result<f64, LocalradError> {
    if !(t > 0.0 && t.is_finite()) || !(v >= 0.0 && v.is_finite()) || !(c_t > 0.0 && c_t.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "talagrand_invalid: t={t}、v={v}、c_T={c_t} 需要 t>0、v≥0、c_T>0"
        )));
    }
    eval_scalar(
        "learn_talagrand_bound",
        &[
            atlas_formula::Value::Scalar(t),
            atlas_formula::Value::Scalar(v),
            atlas_formula::Value::Scalar(c_t),
        ],
    )
}

