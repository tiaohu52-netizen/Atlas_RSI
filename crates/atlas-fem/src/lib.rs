//! atlas-fem —— 有限元方法的数学基础（K 系列 K31 裁决的接入）。
//!
//! K31 的裁决是 `边`：对象是「给定显式网格与椭圆 PDE，Céa 引理、插值误差与刚度矩阵条件数能否闭式给出，并判定离散解的收敛阶与可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Céa 引理、Lagrange 插值误差 O(h^{k+1}) 与刚度矩阵条件数 O(h^{−2}) 是标准结果；后验估计子的可靠性/效率常数未登记（依赖具体估计子）。h ≤ 0 ⇒ undetermined。与 K25（有限差分稳定性）不混：K31 是变分误差。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod fem;
pub mod schema;

pub use fem::{
    cea_bound, evaluate_fem, interpolation_order, stiffness_condition, Fem, FemError,
    FemRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_FEM_REQUEST: &str = "atlas.fem_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_FEM: &str = "atlas.fem/1";

#[cfg(test)]
mod tests;
