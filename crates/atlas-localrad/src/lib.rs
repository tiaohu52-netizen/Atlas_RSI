//! atlas-localrad —— 局部 Rademacher 复杂度与快速率（K 系列 K83 裁决的接入）。
//!
//! K83 的裁决是 `schema`：对象是「一族局部复杂度与快速率的闭式/数值公式」+
//! 「一个把各项分成 `computable_from_KA0_KA1` / `needs_backend` / `undetermined` 的可算性分级」
//! + 「一份局部 vs 全局界差距的 L3 登记」。本 crate 把裁决落成：
//!
//! - 五份 kind：[`schema::SCHEMA_LOCAL_RADEMACHER_REQUEST`] / [`schema::SCHEMA_LOCAL_RADEMACHER`]、
//!   [`schema::SCHEMA_FAST_RATE_REQUEST`] / [`schema::SCHEMA_FAST_RATE_BOUND`]、
//!   [`schema::SCHEMA_COMPLEXITY_PROFILE`]；
//! - 一组纯函数（[`localrad::exact_rademacher_enum`] / [`localrad::local_massart_bound`] /
//!   [`localrad::dudley_entropy_integral_l2_ball`] / [`localrad::fast_rate_bound`] …）；
//! - 一个 estimator 词表项：`local_rademacher`（与 K8 的 `generalization_bound`、
//!   K0 的 `numeric_reduction`、`variance_decomposition` 分列；建边四条件之 4）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的函数值矩阵、覆盖数声明与参数。本 crate 不读任何权重 payload，
//! 不加载任何模型，不训练。
//!
//! # 诚实边界
//!
//! `n > 16` ⇒ `undetermined(enumeration_size_exceeded)`；局部集为空 ⇒ `missing(local_set_empty)`；
//! `β ∉ (0,1]` / `δ ∉ (0,1)` / `K ≤ 0` / `c_D ≤ 0` ⇒ `undetermined`；
//! 界 `> c` 或 `> 1` ⇒ 读数保留但标 `vacuous`。真实对象的经验局部 Rademacher /
//! 学习后类复杂度 ⇒ `needs_backend`（见 `complexity_profile`）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod localrad;
pub mod schema;

pub use localrad::{
    bernstein_condition, complexity_profile, dudley_entropy_integral_l2_ball,
    dudley_entropy_integral_power, evaluate_fast_rate, evaluate_local_rademacher,
    exact_local_rademacher_enum, exact_rademacher_enum, fast_rate_bound, khintchine_bound,
    local_global_gap, local_massart_bound, mcdiarmid_bound, subroot_fixed_point, talagrand_bound,
    upper_incomplete_gamma_3_2, ComplexityProfile, FastRateBound, FastRateRequest,
    LocalRademacher, LocalRademacherRequest, LocalradError, MAX_ENUMERATION_N,
};

/// 局部 Rademacher 请求的 schema 标识。
pub const SCHEMA_LOCAL_RADEMACHER_REQUEST: &str = "atlas.local_rademacher_request/1";
/// 局部 Rademacher 读数的 schema 标识。
pub const SCHEMA_LOCAL_RADEMACHER: &str = "atlas.local_rademacher/1";
/// 快速率请求的 schema 标识。
pub const SCHEMA_FAST_RATE_REQUEST: &str = "atlas.fast_rate_request/1";
/// 快速率界的 schema 标识。
pub const SCHEMA_FAST_RATE_BOUND: &str = "atlas.fast_rate_bound/1";
/// 可算性分级的 schema 标识。
pub const SCHEMA_COMPLEXITY_PROFILE: &str = "atlas.complexity_profile/1";

#[cfg(test)]
mod tests;
