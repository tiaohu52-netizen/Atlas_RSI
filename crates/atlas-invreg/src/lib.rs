//! atlas-invreg —— 反问题正则化与误差界（K 系列 K37 裁决的接入）。
//!
//! K37 的裁决是 `边`：对象是「给定显式反问题（离散不适定系统），Tikhonov / 截断 SVD / 迭代正则化的误差界与偏差—方差分解能否闭式给出，并判定源条件与最优参数选择」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Tikhonov 误差 = 偏差² + 方差与源条件偏差 ≤ C·λ^α 是标准结果；截断 SVD 的最优截断点、L-curve 与差异原则判据未登记为公式（依赖奇异值谱与噪声实现）。λ≤0 / α<0 ⇒ undetermined。与 K1（适定）、K2（低秩）不混：K37 是不适定反问题。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod invreg;
pub mod schema;

pub use invreg::{
    bias, evaluate_invreg, total_error, InvReg, InvRegError, InvRegRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_INVREG_REQUEST: &str = "atlas.invreg_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_INVREG: &str = "atlas.invreg/1";

#[cfg(test)]
mod tests;
