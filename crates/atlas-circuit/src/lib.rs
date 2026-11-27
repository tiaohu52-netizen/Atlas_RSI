//! atlas-circuit —— Transformer 表达力的电路复杂度界（K 系列 K67 裁决的接入）。
//!
//! K67 的裁决是 `schema`：对象是「给定显式深度/宽度与头数，Transformer 表达力的电路复杂度界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Transformer 表达力的 TC⁰ 型上界与分离结果（Merrill–Sabharwal）是标准结果；**具体常数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod circuit;
pub mod schema;

pub use circuit::{
    CircuitError, CircuitRequest, Circuit, circuit_size_bound, evaluate_circuit,
    circuit_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_CIRCUIT_REQUEST: &str = "atlas.circuit_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_CIRCUIT: &str = "atlas.circuit/1";

#[cfg(test)]
mod tests;
