//! 精确 2^n 枚举与 Massart / Khintchine 界（含上不完全 Γ 级数）。

use crate::LocalradError;

use super::error::MAX_ENUMERATION_N;
use super::eval_scalar;

/// 上不完全 Γ 函数的级数截断项数。
const GAMMA_SERIES_TERMS: usize = 200;

/// 上不完全 Γ 函数 `Γ(3/2, x) = Γ(3/2) − x^{3/2}·Σ_{k≥0} (−x)^k/(k!·(3/2+k))`。
///
/// 两条独立路径（级数 / Simpson 数值积分）在 K83 demo 里互证到 `2.16e-13`。
pub fn upper_incomplete_gamma_3_2(x: f64) -> Result<f64, LocalradError> {
    if x < 0.0 {
        return Err(LocalradError::undetermined(format!(
            "gamma_undefined: x = {x} < 0"
        )));
    }
    let gamma_3_2 = std::f64::consts::PI.sqrt() / 2.0;
    if x == 0.0 {
        return Ok(gamma_3_2);
    }
    let x32 = x.powf(1.5);
    let mut term = 1.0f64 / 1.5f64;
    let mut sum = term;
    for k in 1..GAMMA_SERIES_TERMS {
        // term_k = (−x)^k / (k!·(3/2+k))
        term *= -x / (k as f64) * (1.5 + (k - 1) as f64) / (1.5 + k as f64);
        sum += term;
        if term.abs() < 1e-18 * sum.abs().max(1.0) {
            break;
        }
    }
    Ok(gamma_3_2 - x32 * sum)
}

/// 精确（全局）Rademacher 复杂度：枚举 `2^n` 个符号模式。
pub fn exact_rademacher_enum(values: &[Vec<f64>], n: u32) -> Result<f64, LocalradError> {
    if n == 0 || n > MAX_ENUMERATION_N {
        return Err(LocalradError::undetermined(format!(
            "enumeration_size_exceeded: n={n} 不在 [1,{MAX_ENUMERATION_N}]（2^n 枚举超出本线自限）"
        )));
    }
    if values.is_empty() {
        return Err(LocalradError::missing("values_empty: 函数类为空"));
    }
    let total = 1u64 << n;
    let mut acc = 0.0f64;
    for pattern in 0..total {
        let mut best = 0.0f64;
        for row in values {
            if row.len() as u32 != n {
                return Err(LocalradError::undetermined(format!(
                    "ragged_values: 某行宽度 {} ≠ n {}",
                    row.len(),
                    n
                )));
            }
            let mut sum = 0.0f64;
            for i in 0..n {
                let sign = if (pattern >> i) & 1 == 1 { 1.0 } else { -1.0 };
                sum += sign * row[i as usize];
            }
            best = best.max(sum.abs() / n as f64);
        }
        acc += best;
    }
    Ok(acc / total as f64)
}

/// 精确**局部** Rademacher 复杂度：局部集 `{j : Pf_j² ≤ r²}` 上的枚举。
pub fn exact_local_rademacher_enum(
    values: &[Vec<f64>],
    pf2: &[f64],
    r: f64,
) -> Result<f64, LocalradError> {
    if values.len() != pf2.len() {
        return Err(LocalradError::undetermined(format!(
            "pf2_length_mismatch: pf2 长度 {} ≠ 函数数 {}",
            pf2.len(),
            values.len()
        )));
    }
    let r2 = r * r;
    let local: Vec<Vec<f64>> = values
        .iter()
        .zip(pf2.iter())
        .filter(|(_, &p)| p <= r2)
        .map(|(row, _)| row.clone())
        .collect();
    if local.is_empty() {
        return Err(LocalradError::missing(format!(
            "local_set_empty: F_r = ∅（r={r} 之下没有函数）"
        )));
    }
    exact_rademacher_enum(&local, values[0].len() as u32)
}

/// 局部 Massart 界 `c·sqrt(2 ln(2N_r)/n)`（两尾联合界形式）：数学定义唯一来源是公式
/// `learn_local_massart_bound`，生产路径经求值器取值。
pub fn local_massart_bound(c: f64, n: u32, local_set_size: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if local_set_size == 0 {
        return Err(LocalradError::missing(
            "local_set_size_zero: N_r = 0 ⇒ 局部类为空",
        ));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_local_massart_bound",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(local_set_size as f64),
        ],
    )
}

/// Khintchine–Kahane 范数 Rademacher 界 `B·X_max/√n`（前提 `‖x_i‖₂ ≤ X_max`）：
/// 数学定义唯一来源是公式 `learn_khintchine_bound`，生产路径经求值器取值。
pub fn khintchine_bound(b: f64, x_max: f64, n: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(b >= 0.0 && b.is_finite()) || !(x_max >= 0.0 && x_max.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "khintchine_invalid: B={b}、X_max={x_max} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_khintchine_bound",
        &[
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

