//! atlas-online-softmax —— 在线 softmax 的舍入误差累积界（K 系列 K72 裁决的接入）。
//!
//! K72 的裁决是 `边`：对象是「给定显式维度与更新步数，在线 softmax 的舍入误差累积能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 在线 softmax 的误差随更新次数线性增长 `n·u`（与 K0 的归约误差同源但作用于 softmax 归一化）是标准结果；**分块重归一化的常数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod onlinesoftmax;
pub mod schema;

pub use onlinesoftmax::{
    OnlineSoftmaxError, OnlineSoftmaxRequest, OnlineSoftmax, roundoff_growth,
    evaluate_onlinesoftmax, onlinesoftmax_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ONLINESOFTMAX_REQUEST: &str = "atlas.onlinesoftmax_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ONLINESOFTMAX: &str = "atlas.onlinesoftmax/1";

#[cfg(test)]
mod tests;
