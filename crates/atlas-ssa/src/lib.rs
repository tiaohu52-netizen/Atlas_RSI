//! atlas-ssa —— IR 设计与静态单赋值形式（SSA/支配/数据流）（K 系列 K60 裁决的接入）。
//!
//! K60 的裁决是 `schema`：对象是「给定显式控制流图，SSA 构造的 φ 函数数、支配边界与数据流方程能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! SSA 构造的 φ 函数数上界 `O(边数)` 与支配边界计算复杂度是标准结果；**具体寄存器压力未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ssa;
pub mod schema;

pub use ssa::{
    SsaError, SsaRequest, Ssa, phi_bound, dominance_complexity, evaluate_ssa, ssa_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_SSA_REQUEST: &str = "atlas.ssa_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_SSA: &str = "atlas.ssa/1";

#[cfg(test)]
mod tests;
