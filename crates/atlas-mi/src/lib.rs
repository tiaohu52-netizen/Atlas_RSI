//! atlas-mi —— 互信息估计与熵率的可算化（K 系列 K95 裁决的接入）。
//!
//! K95 的裁决是 `schema`：对象是「给定显式直方图与样本数，互信息/熵率的估计误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Miller–Madow 偏差 `O(|X||Y|/n)` 与熵的插件估计偏差是标准结果；**连续变量的密度估计未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod mi;
pub mod schema;

pub use mi::{
    MiError, MiRequest, Mi, miller_madow_bias, evaluate_mi, mi_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_MI_REQUEST: &str = "atlas.mi_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_MI: &str = "atlas.mi/1";

#[cfg(test)]
mod tests;
