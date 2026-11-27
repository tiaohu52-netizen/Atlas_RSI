//! atlas-mmcomplex —— 矩阵乘法的算术复杂度与快速算法（K 系列 K14 裁决的接入）。
//!
//! K14 的裁决是 `schema`：对象是「给定 n，Strassen / 群论算法的算术代价、指数 ω 的当前最好上界与下界能否闭式给出，并分析快速算法的数值稳定性代价」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `ω ≤ 2.3728596` 是 Alman–Vassilevska Williams（2021）的**已发表上界数据**，不是本模块证明的结论；快速算法的后向误差增长因子是 Higham（1990）的多项式因子（标准算法为常数）。与 **K5**（给定稠密算子的 FLOPs）不混：本模块是**算术复杂度理论**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod mmcomplex;
pub mod schema;

pub use mmcomplex::{
    classical_flops, evaluate_mmcomplex, strassen_error_factor, strassen_exponent,
    strassen_order, MmComplex, MmComplexError, MmComplexRequest, OMEGA_BEST_KNOWN,

};

/// 请求端口的载荷标识。
pub const SCHEMA_MMCOMPLEX_REQUEST: &str = "atlas.mmcomplex_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_MMCOMPLEX: &str = "atlas.mmcomplex/1";

#[cfg(test)]
mod tests;
