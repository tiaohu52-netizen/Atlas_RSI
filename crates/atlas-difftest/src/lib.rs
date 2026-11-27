//! atlas-difftest —— 差分测试的统计功效与样本量（K 系列 K66 裁决的接入）。
//!
//! K66 的裁决是 `边`：对象是「给定显式实现数与差异概率，差分测试所需样本量与统计功效能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 差分测试的样本量 `O(log(1/δ)/p)`（p 为单次差异概率）与功效 `1−β` 是标准结果；**差异的相关性未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod difftest;
pub mod schema;

pub use difftest::{
    DiffTestError, DiffTestRequest, DiffTest, sample_size, evaluate_difftest,
    difftest_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_DIFFTEST_REQUEST: &str = "atlas.difftest_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_DIFFTEST: &str = "atlas.difftest/1";

#[cfg(test)]
mod tests;
