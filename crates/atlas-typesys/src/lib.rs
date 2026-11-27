//! atlas-typesys —— 类型系统与效应系统（K 系列 K53 裁决的接入）。
//!
//! K53 的裁决是 `schema`：对象是「给定显式类型规则数与效应标注，类型推导的复杂度与效应传播的可靠性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 类型推导的 `O(n·α(n))`（并查集型）与效应传播的可靠性是标准结果；**具体类型系统的可判定性边界未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod typesys;
pub mod schema;

pub use typesys::{
    TypeSysError, TypeSysRequest, TypeSys, derivation_complexity, evaluate_typesys,
    typesys_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_TYPESYS_REQUEST: &str = "atlas.typesys_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_TYPESYS: &str = "atlas.typesys/1";

#[cfg(test)]
mod tests;
