//! atlas-appcount —— 近似计数与随机采样（K 系列 K51 裁决的接入）。
//!
//! K51 的裁决是 `schema`：对象是「给定显式精度与置信度，近似计数的样本量与误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 近似计数的 `(ε,δ)` 样本量 `O(1/(ε²δ))`（Stockmeyer/Jerrum–Valiant–Vazirani 型）是标准结果；**精确常数依赖哈希族** ⇒ 只登记 leading 阶。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod appcount;
pub mod schema;

pub use appcount::{
    AppCountError, AppCountRequest, AppCount, sample_size, evaluate_appcount,
    appcount_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_APPCOUNT_REQUEST: &str = "atlas.appcount_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_APPCOUNT: &str = "atlas.appcount/1";

#[cfg(test)]
mod tests;
