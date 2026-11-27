//! atlas-synth —— 程序综合（SyGuS / 构造即正确）（K 系列 K65 裁决的接入）。
//!
//! K65 的裁决是 `schema`：对象是「给定显式规格与搜索空间，程序综合的搜索复杂度和构造即正确性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! SyGuS 的 CEGIS 迭代上界与搜索空间大小是标准结果；**具体综合器的性能未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod synth;
pub mod schema;

pub use synth::{
    SynthError, SynthRequest, Synth, search_space, evaluate_synth, synth_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_SYNTH_REQUEST: &str = "atlas.synth_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_SYNTH: &str = "atlas.synth/1";

#[cfg(test)]
mod tests;
