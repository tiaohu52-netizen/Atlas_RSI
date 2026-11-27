//! atlas-repro —— 可复现性与构建系统（K 系列 K63 裁决的接入）。
//!
//! K63 的裁决是 `schema`：对象是「给定显式依赖图与构建步数，构建的可复现性与增量重建的正确性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 确定性构建的依赖闭包与增量重建的正确性条件是标准结果；**分布式构建的缓存一致性未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod repro;
pub mod schema;

pub use repro::{
    ReproError, ReproRequest, Repro, dependency_closure, evaluate_repro, repro_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_REPRO_REQUEST: &str = "atlas.repro_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_REPRO: &str = "atlas.repro/1";

#[cfg(test)]
mod tests;
