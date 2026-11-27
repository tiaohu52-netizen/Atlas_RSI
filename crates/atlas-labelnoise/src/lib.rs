//! atlas-labelnoise —— 数据质量与标签噪声的算术（K 系列 K96 裁决的接入）。
//!
//! K96 的裁决是 `schema`：对象是「给定显式噪声率与样本量，标签噪声对经验风险的影响能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 对称标签噪声的风险偏移 `R_η = (1−η)·R + η·(1−R)` 与可纠（Tarintoni）条件是标准结果；**非对称噪声的识别未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod labelnoise;
pub mod schema;

pub use labelnoise::{
    LabelNoiseError, LabelNoiseRequest, LabelNoise, noisy_risk, evaluate_labelnoise,
    labelnoise_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_LABELNOISE_REQUEST: &str = "atlas.labelnoise_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_LABELNOISE: &str = "atlas.labelnoise/1";

#[cfg(test)]
mod tests;
