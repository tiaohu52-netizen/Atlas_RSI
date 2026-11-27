//! atlas-qtrain —— 量化训练的梯度偏差与误差传播（K 系列 K79 裁决的接入）。
//!
//! K79 的裁决是 `schema`：对象是「给定显式量化步长与梯度方差，量化训练的梯度偏差与误差传播能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 量化梯度的偏差 `O(Δ²)` 与误差传播 `σ²·Δ²`（Δ 为步长）是标准结果；**具体量化器的 STE 常数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod qtrain;
pub mod schema;

pub use qtrain::{
    QTrainError, QTrainRequest, QTrain, gradient_bias, error_propagation, evaluate_qtrain,
    qtrain_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_QTRAIN_REQUEST: &str = "atlas.qtrain_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_QTRAIN: &str = "atlas.qtrain/1";

#[cfg(test)]
mod tests;
