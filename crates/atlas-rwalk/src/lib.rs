//! atlas-rwalk —— 随机游走的混合时间与谱隙（K 系列 K50 裁决的接入）。
//!
//! K50 的裁决是 `schema`：对象是「给定显式转移矩阵的次大特征值，随机游走的混合时间与谱隙能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 谱隙 `γ = 1−λ₂` 与弛豫时间 `1/γ` 是标准结果；与 **K34**（Markov 链混合）相邻但不同：K34 是 Cheeger/conductance，K50 是纯谱隙。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod rwalk;
pub mod schema;

pub use rwalk::{
    RwalkError, RwalkRequest, Rwalk, spectral_gap, evaluate_rwalk, rwalk_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_RWALK_REQUEST: &str = "atlas.rwalk_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_RWALK: &str = "atlas.rwalk/1";

#[cfg(test)]
mod tests;
