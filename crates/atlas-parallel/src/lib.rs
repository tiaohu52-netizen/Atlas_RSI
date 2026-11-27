//! atlas-parallel —— 并行与分布式算法的 work-span 与通信复杂度（K 系列 K44 裁决的接入）。
//!
//! K44 的裁决是 `边`：对象是「给定显式 work/span/处理器数，并行算法的 work-span 界、加速比与通信量能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Brent 型 work-span `W/p + S`、Amdahl 加速比 `1/(f + (1−f)/p)` 与通信量 `消息数 × 字数` 是标准结果；**具体网络的通信下界依赖拓扑** ⇒ 未登记。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod parallel;
pub mod schema;

pub use parallel::{
    ParallelError, ParallelRequest, Parallel, work_span_time, amdahl_speedup, communication_volume,
    evaluate_parallel, parallel_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_PARALLEL_REQUEST: &str = "atlas.parallel_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_PARALLEL: &str = "atlas.parallel/1";

#[cfg(test)]
mod tests;
