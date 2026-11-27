//! atlas-posenc —— 位置编码的代数结构与等价类（K 系列 K70 裁决的接入）。
//!
//! K70 的裁决是 `schema`：对象是「给定显式频率集与维度，位置编码的等价类与混叠条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 频率集的代数无关性与混叠条件（K3 的负结果）是标准结果；**具体编码的可学习性未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod posenc;
pub mod schema;

pub use posenc::{
    PosEncError, PosEncRequest, PosEnc, independent_frequencies, evaluate_posenc,
    posenc_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_POSENC_REQUEST: &str = "atlas.posenc_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_POSENC: &str = "atlas.posenc/1";

#[cfg(test)]
mod tests;
