//! atlas-online —— 在线学习的遗憾界（K 系列 K48 裁决的接入）。
//!
//! K48 的裁决是 `边`：对象是「给定显式轮数与损失范围，在线学习遗憾界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Hedge 型 `O(√(T log N))` 与跟随正则化 leader 的 `O(√T)` 是标准结果；**精确常数依赖学习率调度** ⇒ 只登记 leading 阶。与 K8（学习理论界）相邻但不同：K8 是统计泛化界，K48 是在线遗憾。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod online;
pub mod schema;

pub use online::{
    OnlineError, OnlineRequest, Online, hedge_bound, ftrl_bound, evaluate_online,
    online_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ONLINE_REQUEST: &str = "atlas.online_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ONLINE: &str = "atlas.online/1";

#[cfg(test)]
mod tests;
