//! atlas-init —— 初始化方案的谱条件与信号传播（K 系列 K73 裁决的接入）。
//!
//! K73 的裁决是 `schema`：对象是「给定显式权重方差与深度，初始化的谱条件与信号传播能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Xavier/He 初始化的方差条件 `Var = 2/(fan_in+fan_out)` 与深度方向信号传播是标准结果；**具体架构的临界点未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod init;
pub mod schema;

pub use init::{
    InitError, InitRequest, Init, xavier_variance, evaluate_init, init_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_INIT_REQUEST: &str = "atlas.init_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_INIT: &str = "atlas.init/1";

#[cfg(test)]
mod tests;
