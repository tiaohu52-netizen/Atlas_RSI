//! atlas-gnn —— 图神经网络表达力与 WL 检验（K 系列 K94 裁决的接入）。
//!
//! K94 的裁决是 `schema`：对象是「给定显式层数与度数分布，GNN 的表达力上界（WL 等价）能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 消息传递 GNN 的表达力 ≤ 1-WL 检验（Xu–Leskovec）与度数判别增强是标准结果；**具体图的同构判定未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod gnn;
pub mod schema;

pub use gnn::{
    GnnError, GnnRequest, Gnn, wl_rounds_bound, evaluate_gnn, gnn_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_GNN_REQUEST: &str = "atlas.gnn_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_GNN: &str = "atlas.gnn/1";

#[cfg(test)]
mod tests;
