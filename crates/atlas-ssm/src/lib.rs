//! atlas-ssm —— 状态空间模型的离散化稳定性与状态维数（K 系列 K68 裁决的接入）。
//!
//! K68 的裁决是 `schema`：对象是「给定显式连续系统矩阵与步长，SSM 离散化的稳定性与状态维数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 零阶保持离散化的稳定性条件与状态维数 `d·k` 是标准结果；**具体离散化格式的误差常数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ssm;
pub mod schema;

pub use ssm::{
    SsmError, SsmRequest, Ssm, state_dim, evaluate_ssm, ssm_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_SSM_REQUEST: &str = "atlas.ssm_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_SSM: &str = "atlas.ssm/1";

#[cfg(test)]
mod tests;
