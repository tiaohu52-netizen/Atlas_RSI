//! atlas-actsparsity —— 激活稀疏性与死神经元分数（K 系列 K81 裁决的接入）。
//!
//! K81 的裁决是 `schema`：对象是「给定显式激活率与神经元数，激活稀疏性与死神经元分数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 激活稀疏性 `P(activation = 0)` 与死神经元分数 `P(永久为 0)` 是定义性闭量；**训练动力学依赖未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod actsparsity;
pub mod schema;

pub use actsparsity::{
    ActSparseError, ActSparseRequest, ActSparse, sparsity, evaluate_actsparsity,
    actsparsity_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ACTSPARSITY_REQUEST: &str = "atlas.actsparsity_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ACTSPARSITY: &str = "atlas.actsparsity/1";

#[cfg(test)]
mod tests;
