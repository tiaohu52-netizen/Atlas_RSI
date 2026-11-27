//! atlas-sparseatt —— 稀疏注意力模式的表达力（K 系列 K77 裁决的接入）。
//!
//! K77 的裁决是 `schema`：对象是「给定显式稀疏模式与非零率，稀疏注意力的表达力与逼近误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 稀疏注意力的模式计数 `C(n, k)` 与逼近误差随稀疏率的衰减是标准结果；**具体模式的最优选择未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod sparseatt;
pub mod schema;

pub use sparseatt::{
    SparseAttError, SparseAttRequest, SparseAtt, pattern_count_bound, evaluate_sparseatt,
    sparseatt_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_SPARSEATT_REQUEST: &str = "atlas.sparseatt_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_SPARSEATT: &str = "atlas.sparseatt/1";

#[cfg(test)]
mod tests;
