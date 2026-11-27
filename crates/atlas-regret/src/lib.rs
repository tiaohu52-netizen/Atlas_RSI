//! atlas-regret —— 在线学习的遗憾界（ML 理论轴）（K 系列 K84 裁决的接入）。
//!
//! K84 的裁决是 `边`：对象是「给定显式轮数与专家数，在线学习的遗憾界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Hedge/FTRL 型 `O(√(T log N))` 是标准结果；与 **K48**（算法轴在线遗憾）同一族但落点不同（ML 理论 vs 算法），本项登记在 `learning` 组件。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod regret;
pub mod schema;

pub use regret::{
    RegretError, RegretRequest, Regret, regret_bound, evaluate_regret, regret_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_REGRET_REQUEST: &str = "atlas.regret_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_REGRET: &str = "atlas.regret/1";

#[cfg(test)]
mod tests;
