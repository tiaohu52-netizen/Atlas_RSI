//! atlas-modelcheck —— 模型检验与时序逻辑（K 系列 K55 裁决的接入）。
//!
//! K55 的裁决是 `schema`：对象是「给定显式 Kripke 结构与 LTL/CTL 公式长度，模型检验的复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! LTL 模型检验的 `PSPACE` 与 CTL 的 `P` 复杂度、状态爆炸 `O(|S|·|φ|)` 是标准结果；**SAT 编码的具体系数未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod modelcheck;
pub mod schema;

pub use modelcheck::{
    ModelCheckError, ModelCheckRequest, ModelCheck, ctl_complexity, evaluate_modelcheck,
    modelcheck_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_MODELCHECK_REQUEST: &str = "atlas.modelcheck_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_MODELCHECK: &str = "atlas.modelcheck/1";

#[cfg(test)]
mod tests;
