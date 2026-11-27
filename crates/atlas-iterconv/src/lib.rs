//! atlas-iterconv —— 迭代线性系统求解器的收敛谱理论（K 系列 K10 裁决的接入）。
//!
//! K10 的裁决是 `边`：对象是「给定显式矩阵 `A`（或 SPD/对称结构声明）与右端 `b`，
//! Jacobi / Gauss–Seidel / SOR / Richardson / Chebyshev 半迭代 / CG / GMRES 的收敛率能否由
//! 谱半径、条件数与谱簇闭式给出，并给出收敛/发散的可计算判据」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_ITERCONV_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ITERCONV`]（产物）；
//! - 一个 estimator 名：`iterative_solver_convergence`（与 **K1** 的直接法后向误差界、
//!   **K7** 的优化器离散动力系统稳定性均不混；建边四条件之 4）；
//! - 一组纯函数（[`iterconv::stationary_rate`] / [`iterconv::sor_optimal_omega`] /
//!   [`iterconv::cg_rate`] / [`iterconv::cg_error_bound`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的谱半径 / 条件数 / SOR 松弛因子与迭代次数。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行迭代或矩阵-向量乘；真实矩阵谱
//! ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! **GMRES 的收敛率不能由 κ 单独闭式给出**（Greenbaum）：本 crate 对 GMRES 一律产出
//! `undetermined(gmres_needs_spectrum)`，**不**用 CG 率冒充。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod iterconv;
pub mod schema;

pub use iterconv::{
    cg_error_bound, cg_rate, evaluate_iterconv, sor_optimal_omega, stationary_rate, IterConv,
    IterConvError, IterConvRequest, METHODS,
};

/// 迭代法收敛请求端口的载荷标识。
pub const SCHEMA_ITERCONV_REQUEST: &str = "atlas.iterconv_request/1";
/// 迭代法收敛读数的 schema 标识。
pub const SCHEMA_ITERCONV: &str = "atlas.iterconv/1";

#[cfg(test)]
mod tests;
