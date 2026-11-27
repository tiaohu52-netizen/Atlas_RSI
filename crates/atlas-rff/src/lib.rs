//! atlas-rff —— 随机特征注意力的近似误差界（K 系列 K76 裁决的接入）。
//!
//! K76 的裁决是 `schema`：对象是「给定显式特征维数与样本数，随机特征注意力的近似误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 随机特征近似核的误差 `O(1/√D)`（D 为特征维数，Rahimi–Recht）与 JL 型界是标准结果；**注意力的 softmax 非线性未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod rff;
pub mod schema;

pub use rff::{
    RffError, RffRequest, Rff, error_bound, evaluate_rff, rff_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_RFF_REQUEST: &str = "atlas.rff_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_RFF: &str = "atlas.rff/1";

#[cfg(test)]
mod tests;
