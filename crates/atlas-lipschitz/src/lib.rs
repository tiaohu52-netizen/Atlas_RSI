//! atlas-lipschitz —— Transformer 的 Lipschitz 常数与算子范数（K 系列 K74 裁决的接入）。
//!
//! K74 的裁决是 `schema`：对象是「给定显式层谱范数与注意力温度，Transformer 的 Lipschitz 常数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Lipschitz 常数的层间乘积上界 `∏‖W_i‖` 与注意力温度的缩放是标准结果；**具体数据相关的 Lipschitz 常数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod lipschitz;
pub mod schema;

pub use lipschitz::{
    LipschitzError, LipschitzRequest, Lipschitz, lipschitz_bound, evaluate_lipschitz,
    lipschitz_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_LIPSCHITZ_REQUEST: &str = "atlas.lipschitz_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_LIPSCHITZ: &str = "atlas.lipschitz/1";

#[cfg(test)]
mod tests;
