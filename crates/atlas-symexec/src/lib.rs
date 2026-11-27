//! atlas-symexec —— 符号执行与路径约束（K 系列 K59 裁决的接入）。
//!
//! K59 的裁决是 `边`：对象是「给定显式分支数与路径约束长度，符号执行的路径爆炸与约束求解代价能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 路径数上界 `2^分支数` 与约束求解的 NP-hard 性是标准结果；**具体求解器的性能依赖编码** ⇒ 未登记。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod symexec;
pub mod schema;

pub use symexec::{
    SymExecError, SymExecRequest, SymExec, path_count_bound, evaluate_symexec,
    symexec_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_SYMEXEC_REQUEST: &str = "atlas.symexec_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_SYMEXEC: &str = "atlas.symexec/1";

#[cfg(test)]
mod tests;
