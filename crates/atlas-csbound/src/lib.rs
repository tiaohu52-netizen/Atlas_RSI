//! atlas-csbound —— 压缩感知的恢复界（ML 理论轴）（K 系列 K92 裁决的接入）。
//!
//! K92 的裁决是 `schema`：对象是「给定显式稀疏度与测量数，压缩感知的恢复界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 互相干型恢复条件 `k < (1+1/μ)/2` 与 RIP 型 `δ_2k < √2−1` 是标准结果；与 **K32** 相邻但落点不同（ML 理论 vs 科学计算）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod csbound;
pub mod schema;

pub use csbound::{
    CsBoundError, CsBoundRequest, CsBound, coherence_bound, evaluate_csbound,
    csbound_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_CSBOUND_REQUEST: &str = "atlas.csbound_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_CSBOUND: &str = "atlas.csbound/1";

#[cfg(test)]
mod tests;
