//! atlas-distill —— 知识蒸馏的误差界（K 系列 K78 裁决的接入）。
//!
//! K78 的裁决是 `schema`：对象是「给定显式教师/学生容量与温度，蒸馏的误差界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 蒸馏误差的教师逼近项 + 学生拟合项分解与温度缩放是标准结果；**具体架构的最优温度未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod distill;
pub mod schema;

pub use distill::{
    DistillError, DistillRequest, Distill, distill_error, temperature_scaling, evaluate_distill, distill_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_DISTILL_REQUEST: &str = "atlas.distill_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_DISTILL: &str = "atlas.distill/1";

#[cfg(test)]
mod tests;
