//! atlas-depthsep —— 深度分离定理的定量形式（K 系列 K75 裁决的接入）。
//!
//! K75 的裁决是 `schema`：对象是「给定显式深度与宽度，深度分离的定量优势能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 深度分离的指数优势 `exp(d)` vs 多项式宽度（Eldan–Shamir 型）是标准结果；**具体函数的构造未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod depthsep;
pub mod schema;

pub use depthsep::{
    DepthSepError, DepthSepRequest, DepthSep, advantage, evaluate_depthsep,
    depthsep_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_DEPTHSEP_REQUEST: &str = "atlas.depthsep_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_DEPTHSEP: &str = "atlas.depthsep/1";

#[cfg(test)]
mod tests;
