//! 容量算术：每专家容量、丢弃分配数、丢弃率与最小零丢弃容量。
//!
//! 实容量口径经公式取值；两个 floor 口径（`per_expert_floor` / `global_floor`）
//! 需要 floor 内核，公式语言没有，留在 Rust（模块文档具名的未登记项，不冒充已登记）。

use super::contracts::CapacityConvention;
use super::errors::MoeError;
use super::eval_scalar;
/// 每专家容量 `C(c)`（口径由 [`CapacityConvention`] 决定）。
///
/// 实容量口径经公式 `moe_capacity_per_expert` 取值；两个 floor 口径
/// （`per_expert_floor` / `global_floor`）需要 `floor` 内核，公式语言没有，
/// 留在 Rust（模块文档具名的未登记项，不冒充已登记）。
pub fn capacity(
    c: f64,
    convention: CapacityConvention,
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    if !c.is_finite() || !n_tokens.is_finite() || !top_k.is_finite() || !n_experts.is_finite() {
        return Err(MoeError::undetermined(format!(
            "capacity_invalid: c={c}、T={n_tokens}、k={top_k}、E={n_experts} 必须有限"
        )));
    }
    if n_experts <= 0.0 {
        return Err(MoeError::undetermined("capacity_undefined: E ≤ 0"));
    }
    match convention {
        CapacityConvention::PerExpertReal => eval_scalar(
            "moe_capacity_per_expert",
            &[
                atlas_formula::Value::Scalar(c),
                atlas_formula::Value::Scalar(n_tokens),
                atlas_formula::Value::Scalar(top_k),
                atlas_formula::Value::Scalar(n_experts),
            ],
        ),
        // floor 不在公式语言里：这两条口径是 Rust 唯一实现（未登记项）。
        CapacityConvention::PerExpertFloor => Ok((c * n_tokens * top_k / n_experts).floor()),
        CapacityConvention::GlobalFloor => Ok((c * n_tokens * top_k).floor()),
    }
}

/// 丢弃的分配数 `D(c) = Σ_e max(0, L_e − C(c))`：数学定义唯一来源是公式
/// `moe_dropped_assignments`（均匀容量数组是逐专家容量的特例），生产路径经求值器取值。
pub fn dropped_assignments(loads: &[f64], capacity: f64) -> Result<f64, MoeError> {
    eval_scalar(
        "moe_dropped_assignments",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Vector(vec![capacity; loads.len()]),
        ],
    )
}

/// 分配级丢弃率 `δ(c) = D(c)/(T·k)`：数学定义唯一来源是公式 `moe_drop_rate_total`
/// （总分配数 T·k 显式进入公式），生产路径经求值器取值。
pub fn drop_rate(
    loads: &[f64],
    c: f64,
    convention: CapacityConvention,
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    let total = n_tokens * top_k;
    if !(total > 0.0) {
        return Err(MoeError::undetermined("drop_rate_undefined: T·k ≤ 0"));
    }
    let capacity = capacity(c, convention, n_tokens, top_k, n_experts)?;
    eval_scalar(
        "moe_drop_rate_total",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Vector(vec![capacity; loads.len()]),
            atlas_formula::Value::Scalar(total),
        ],
    )
}

/// 最小零丢弃容量因子 `c* = E·max_e L_e/(T·k)`（实容量口径，精确）：数学定义唯一
/// 来源是公式 `moe_min_zero_drop_capacity`，生产路径经求值器取值；`balanced = T·k/E`
/// 是形状算术，留在 Rust。
pub fn min_zero_drop_capacity(
    loads: &[f64],
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    if !n_tokens.is_finite() || !top_k.is_finite() || !n_experts.is_finite() {
        return Err(MoeError::undetermined(format!(
            "min_zero_drop_invalid: T={n_tokens}、k={top_k}、E={n_experts} 必须有限"
        )));
    }
    if n_experts <= 0.0 || n_tokens * top_k <= 0.0 {
        return Err(MoeError::undetermined(
            "min_zero_drop_undefined: 需要 E > 0 且 T·k > 0",
        ));
    }
    let balanced = n_tokens * top_k / n_experts;
    eval_scalar(
        "moe_min_zero_drop_capacity",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Scalar(balanced),
        ],
    )
}
