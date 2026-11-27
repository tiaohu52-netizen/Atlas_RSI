//! atlas-optlegit —— 编译器优化的合法性：依赖与别名分析（K 系列 K56 裁决的接入）。
//!
//! K56 的裁决是 `边`：对象是「给定显式依赖图与候选交换/重排，优化是否保持语义能否闭式判定」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 依赖图的传递闭包与别名不相交判据是标准结果；**指针别名分析的一般情形不可判定** ⇒ 只接受显式依赖声明。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod optlegit;
pub mod schema;

pub use optlegit::{
    OptLegitError, OptLegitRequest, OptLegit, dependence_length, evaluate_optlegit,
    optlegit_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_OPTLEGIT_REQUEST: &str = "atlas.optlegit_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_OPTLEGIT: &str = "atlas.optlegit/1";

#[cfg(test)]
mod tests;
