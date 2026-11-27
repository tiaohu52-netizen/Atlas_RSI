//! atlas-streaming —— 在线/流式算法的空间下界与竞争比（K 系列 K43 裁决的接入）。
//!
//! K43 的裁决是 `schema`：对象是「给定显式问题规模与精度，流式算法的空间下界与竞争比能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! heavy hitter 的空间下界 `Ω(1/ε)` 与竞争比 `alg/opt` 是定义性闭式量；**具体下界的常数依赖规约** ⇒ 只登记 leading 阶。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod streaming;
pub mod schema;

pub use streaming::{
    StreamingError, StreamingRequest, Streaming, heavy_hitter_space, competitive_ratio,
    evaluate_streaming, streaming_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_STREAMING_REQUEST: &str = "atlas.streaming_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_STREAMING: &str = "atlas.streaming/1";

#[cfg(test)]
mod tests;
