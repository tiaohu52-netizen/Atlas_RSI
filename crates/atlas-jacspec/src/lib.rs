//! atlas-jacspec —— 残差网络的动态等距与 Jacobian 谱（K 系列 K82 裁决的接入）。
//!
//! K82 的裁决是 `schema`：对象是「给定显式 Jacobian 奇异值与深度，残差网络的动态等距条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 动态等距条件 `σ_max(J) ≈ 1`（Jacot 型）与奇异值分布是标准结果；**具体初始化的谱未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod jacspec;
pub mod schema;

pub use jacspec::{
    JacSpecError, JacSpecRequest, JacSpec, deviation, evaluate_jacspec, jacspec_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_JACSPEC_REQUEST: &str = "atlas.jacspec_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_JACSPEC: &str = "atlas.jacspec/1";

#[cfg(test)]
mod tests;
