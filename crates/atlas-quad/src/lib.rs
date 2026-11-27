//! atlas-quad —— 数值积分与高斯求积的误差理论（K 系列 K26 裁决的接入）。
//!
//! K26 的裁决是 `边`：对象是「给定显式被积函数与区间，Gauss-Legendre / Clenshaw-Curtis 求积的误差能否由 Peano 核/解析延拓闭式界定，并判定何时谱精度成立」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Gauss 求积对 2n−1 次多项式精确、解析函数误差 ≤ C·ρ^{−2n}（Bernstein 椭圆参数 ρ）是标准结果；Peano 核余项与 Euler–Maclaurin 系数未登记（依赖被积函数导数）。ρ ≤ 1 ⇒ undetermined(rho_not_analytic)。与 K0（算术误差）、K27（QMC）不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod quad;
pub mod schema;

pub use quad::{
    evaluate_quad, gauss_exactness_degree, spectral_error_bound, Quad, QuadError,
    QuadRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_QUAD_REQUEST: &str = "atlas.quad_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_QUAD: &str = "atlas.quad/1";

#[cfg(test)]
mod tests;
