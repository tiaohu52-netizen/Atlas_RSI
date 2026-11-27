//! atlas-uq —— 不确定性量化的数值方法（K 系列 K28 裁决的接入）。
//!
//! K28 的裁决是 `schema`：对象是「一族闭式/可算的 UQ 估计量（PCE 系数、Sobol 主/总/交互指数、
//! Morris `μ*`/`σ`、PCE 截断残差）」+「一个可算性分级」+「一组状态语义」。本 crate 把裁决落成：
//!
//! - 六份 kind：三份产物（[`schema::SCHEMA_PCE_EXPANSION`] / [`schema::SCHEMA_SOBOL_INDICES`] /
//!   [`schema::SCHEMA_MORRIS_SCREENING`]）与三份输入端口；
//! - 一个 estimator 词表项：`sobol_total_index`（与 `prescribe.variance` 的臂/seed 级方差分解、
//!   `uncertainty.propagate` 的 `first_order_linear`、`population_variance` 均不混；
//!   同族另登记 `pce_coefficient` / `pce_variance` / `pce_truncation_residual` /
//!   `sobol_main_index` / `sobol_interaction_index` / `morris_mu_star` / `morris_sigma`）；
//! - 一组纯函数（[`uq::evaluate_pce`] / [`uq::evaluate_sobol`] / [`uq::evaluate_morris`] …）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的多项式函数 `f`、显式输入分布声明、维度、次数与样本量。
//! 本 crate 不读任何权重 payload，不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! 输入分布只支持**均匀**（Legendre 基）；其他族 ⇒ `undetermined(distribution_family_unsupported)`，
//! **不硬编码**。`V ≤ zero_tol` ⇒ `undetermined(vanishing_variance)`。真实模型的可观测量绑定
//! ⇒ `needs_backend`（缺 L1/L2 的函数求值）。PCE 系数的期望/张量求积、multi-index 枚举、
//! Saltelli 采样与 bootstrap 都**不在公式语言里**（无 `expectation`/`quad` 原语），如实登记。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod uq;

pub use uq::{
    evaluate_morris, evaluate_pce, evaluate_sobol, morris_elementary_effects, morris_reference,
    polynomial_reference, grade, InputDecl, MorrisRequest, MorrisScreening, PceCoefficient,
    PceExpansion, PceRequest, Polynomial, SobolEntry, SobolIndices, SobolRequest, Truncation,
    UqError,
};

/// PCE 展开请求的 schema 标识。
pub const SCHEMA_PCE_REQUEST: &str = "atlas.pce_expansion_request/1";
/// PCE 展开的 schema 标识。
pub const SCHEMA_PCE_EXPANSION: &str = "atlas.pce_expansion/1";
/// Sobol 指数请求的 schema 标识。
pub const SCHEMA_SOBOL_REQUEST: &str = "atlas.sobol_indices_request/1";
/// Sobol 指数的 schema 标识。
pub const SCHEMA_SOBOL_INDICES: &str = "atlas.sobol_indices/1";
/// Morris 筛选请求的 schema 标识。
pub const SCHEMA_MORRIS_REQUEST: &str = "atlas.morris_screening_request/1";
/// Morris 筛选的 schema 标识。
pub const SCHEMA_MORRIS_SCREENING: &str = "atlas.morris_screening/1";

#[cfg(test)]
mod tests;
