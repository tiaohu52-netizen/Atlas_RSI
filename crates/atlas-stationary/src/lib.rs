//! atlas-stationary —— 非凸优化的驻点界与加速收敛（K 系列 K87 裁决的接入）。
//!
//! K87 的裁决是 `schema`：对象是「给定显式梯度精度与条件数，非凸优化的驻点界与加速收敛率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 一阶驻点界 `O(1/ε²)`（非凸）与 Nesterov 加速 `O(1/ε)`（凸）是标准结果；**具体超参数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod stationary;
pub mod schema;

pub use stationary::{
    StationaryError, StationaryRequest, Stationary, stationary_bound, evaluate_stationary,
    stationary_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_STATIONARY_REQUEST: &str = "atlas.stationary_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_STATIONARY: &str = "atlas.stationary/1";

#[cfg(test)]
mod tests;
