//! atlas-format —— 配置/格式语义与解析器歧义（K 系列 K62 裁决的接入）。
//!
//! K62 的裁决是 `schema`：对象是「给定显式文法产生式与 token 数，解析树的歧义性与语法错误定位能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! LR(1) 的无歧义性与二义文法的判定是标准结果；**自然语言格式的歧义度量未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod format;
pub mod schema;

pub use format::{
    FormatError, FormatRequest, Format, lr_states_bound, evaluate_format, format_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_FORMAT_REQUEST: &str = "atlas.format_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_FORMAT: &str = "atlas.format/1";

#[cfg(test)]
mod tests;
