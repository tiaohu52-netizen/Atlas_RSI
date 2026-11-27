//! atlas-analysis —— 静态分析与抽象解释（K 系列 K52 裁决的接入）。
//!
//! K52 的裁决是 `组件`：对象是「给定显式控制流图与抽象域，抽象解释的可达性过近似与不动点迭代能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 抽象解释的不动点迭代次数上界 `O(|状态|·|转移|)` 与 widening 的终止性是标准结果；**具体抽象域的最佳化未登记**。K52 是 87 个候选里唯一的 `组件` 裁决，按用户口径新增组件。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod analysis;
pub mod schema;

pub use analysis::{
    AnalysisError, AnalysisRequest, Analysis, fixpoint_bound, evaluate_analysis,
    analysis_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_ANALYSIS_REQUEST: &str = "atlas.analysis_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_ANALYSIS: &str = "atlas.analysis/1";

#[cfg(test)]
mod tests;
