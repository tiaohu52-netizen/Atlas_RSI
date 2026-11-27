//! atlas-oracle —— 数值优化的 Oracle 复杂度下界（K 系列 K46 裁决的接入）。
//!
//! K46 的裁决是 `schema`：对象是「给定显式维度、精度与光滑性，凸优化的 Oracle 复杂度下界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 一阶 Oracle 的下界 `Ω(1/ε²)`（非光滑凸）与 `Ω(√κ·log(1/ε))`（光滑强凸，Nesterov）是标准结果；**高阶 Oracle 的下界依赖张量阶** ⇒ 只登记一阶。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod oracle;
pub mod schema;

pub use oracle::{
    OracleError, OracleRequest, Oracle, nonsmooth_lower_bound, smooth_lower_bound, evaluate_oracle,
    oracle_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ORACLE_REQUEST: &str = "atlas.oracle_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ORACLE: &str = "atlas.oracle/1";

#[cfg(test)]
mod tests;
