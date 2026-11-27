//! atlas-dp —— 差分隐私的预算合成算术（K 系列 K88 裁决的接入）。
//!
//! K88 的裁决是 `边`：对象是「给定显式每步隐私预算与组合数，差分隐私的合成预算能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 基本组合 `ε_total = k·ε`（线性合成）与高级组合 `O(√(k·log(1/δ))·ε + k·ε·e^ε)`（Dwork–Rothblum–Vadhan）是标准结果；**具体机制的噪声校准未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod dp;
pub mod schema;

pub use dp::{
    DpError, DpRequest, Dp, basic_composition, advanced_composition, evaluate_dp,
    dp_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_DP_REQUEST: &str = "atlas.dp_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_DP: &str = "atlas.dp/1";

#[cfg(test)]
mod tests;
