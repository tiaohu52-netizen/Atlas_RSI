//! atlas-causal —— 因果图的可辨识性与 do-演算（K 系列 K89 裁决的接入）。
//!
//! K89 的裁决是 `schema`：对象是「给定显式 DAG 与干预变量，因果效应的可辨识性与 do-演算能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 后门准则与前门准则的可辨识性条件是标准结果；**具体图结构的可辨识性判定需要图遍历** ⇒ 只接受显式声明。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod causal;
pub mod schema;

pub use causal::{
    CausalError, CausalRequest, Causal, adjustment_terms, evaluate_causal, causal_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_CAUSAL_REQUEST: &str = "atlas.causal_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_CAUSAL: &str = "atlas.causal/1";

#[cfg(test)]
mod tests;
