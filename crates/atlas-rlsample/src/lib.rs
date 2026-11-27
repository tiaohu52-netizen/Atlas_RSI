//! atlas-rlsample —— 强化学习的样本复杂度（K 系列 K85 裁决的接入）。
//!
//! K85 的裁决是 `schema`：对象是「给定显式状态/动作数与 horizon，强化学习的样本复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! tabular MDP 的样本复杂度 `O(SA·H/ε²)`（Azar–Munos–Kakade 型）是标准结果；**函数逼近情形未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod rlsample;
pub mod schema;

pub use rlsample::{
    RlSampleError, RlSampleRequest, RlSample, sample_complexity, evaluate_rlsample,
    rlsample_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_RLSAMPLE_REQUEST: &str = "atlas.rlsample_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_RLSAMPLE: &str = "atlas.rlsample/1";

#[cfg(test)]
mod tests;
