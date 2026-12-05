//! iid-null 参照：CV、死专家期望与丢弃期望。
//!
//! 参照闭式经公式求值器取值；二项有限和（`E[max(0, L − C)]`）需要循环与
//! 对数空间递推，公式语言无循环，是 Rust 唯一实现（模块文档具名的未登记项）。

use super::capacity_curve::capacity;
use super::contracts::CapacityConvention;
use super::errors::MoeError;
use super::eval_scalar;
/// iid-null 参照 `CV_null = sqrt((E−k)/(T·k))`（精确恒等式对**平方**成立）：
/// 数学定义唯一来源是公式 `moe_null_cv`，生产路径经求值器取值；域校验留在本 crate。
pub fn null_cv(n_experts: f64, top_k: f64, n_tokens: f64) -> Result<f64, MoeError> {
    let denominator = n_tokens * top_k;
    if denominator <= 0.0 {
        return Err(MoeError::undetermined("null_cv_undefined: T·k ≤ 0"));
    }
    if top_k > n_experts {
        return Err(MoeError::undetermined(format!(
            "null_cv_undefined: E−k < 0（k={top_k} > E={n_experts}）"
        )));
    }
    eval_scalar(
        "moe_null_cv",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(top_k),
            atlas_formula::Value::Scalar(n_tokens),
        ],
    )
}

/// iid-null 参照 `E[dead] = E·(1−k/E)^T`：数学定义唯一来源是公式
/// `moe_null_dead_expectation`（exp∘log 形式防下溢），生产路径经求值器取值。
/// `k ≥ E` 的域边界：每个专家都被每个 token 选中，死专家期望精确为 0
/// （ln 0 不在公式定义域），由本 crate 的域分支给出，不是第二份算式。
pub fn null_dead_expectation(n_experts: f64, top_k: f64, n_tokens: f64) -> Result<f64, MoeError> {
    if n_experts <= 0.0 {
        return Err(MoeError::undetermined("null_dead_undefined: E ≤ 0"));
    }
    if top_k >= n_experts {
        return Ok(0.0);
    }
    eval_scalar(
        "moe_null_dead_expectation",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(top_k),
            atlas_formula::Value::Scalar(n_tokens),
        ],
    )
}

/// iid-null 参照 `E[δ(c)] = (E/(T·k))·E[max(0, L − C)]`，`L ~ Bin(T, k/E)`。
///
/// 外层标量换算的唯一来源是公式 `moe_null_drop_expectation`，经求值器取值；
/// 二项有限和 `E[max(0, L − C)]` 需要循环与对数空间递推，公式语言无循环，
/// `binomial_expectation_excess` 是 Rust 唯一实现（模块文档具名的未登记项）。
pub fn null_drop_expectation(
    n_experts: f64,
    top_k: f64,
    n_tokens: u32,
    c: f64,
    convention: CapacityConvention,
) -> Result<f64, MoeError> {
    if n_tokens > 100_000 {
        return Err(MoeError::undetermined(format!(
            "binomial_sum_too_large: T={n_tokens} > 100000 ⇒ 精确有限和超出本线自限"
        )));
    }
    let total = n_tokens as f64 * top_k;
    if !(total > 0.0) {
        return Err(MoeError::undetermined("null_drop_undefined: T·k ≤ 0"));
    }
    let capacity = capacity(c, convention, n_tokens as f64, top_k, n_experts)?;
    let excess = binomial_expectation_excess(n_tokens, top_k / n_experts, capacity)?;
    eval_scalar(
        "moe_null_drop_expectation",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(total),
            atlas_formula::Value::Scalar(excess),
        ],
    )
}

/// `E[max(0, L − C)]`，`L ~ Bin(T, p)`，用对数空间递推算精确有限和。
fn binomial_expectation_excess(
    t: u32,
    p: f64,
    capacity: f64,
) -> Result<f64, MoeError> {
    if !(0.0..=1.0).contains(&p) {
        return Err(MoeError::undetermined(format!(
            "binomial_p_out_of_range: p = {p} 不在 [0,1]"
        )));
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok((t as f64 - capacity).max(0.0));
    }
    let start = capacity.floor().max(-1.0) as i64 + 1;
    let start = start.max(0) as u32;
    if start > t {
        return Ok(0.0);
    }
    let ln_1mp = (1.0 - p).ln();
    let ln_p = p.ln();
    let mut ln_pmf = t as f64 * ln_1mp;
    let mut sum = 0.0f64;
    for l in 0..=t {
        if l >= start {
            sum += (l as f64 - capacity).max(0.0) * ln_pmf.exp();
        }
        ln_pmf += ((t - l) as f64).ln() - ((l + 1) as f64).ln() + ln_p - ln_1mp;
    }
    Ok(sum)
}
