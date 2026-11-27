//! atlas-task —— 原始输出 → 任务级答案的规范化与比较。
//!
//! 跨模型比较不能直接比字符串：tokenizer、空白、大小写、别名与多候选
//! 会产生「看起来不同/相同」的假象。本组件把规范化规则**当数据**消费：
//! 规则由调用方声明（裁剪、大小写、字符表、别名表、允许答案集），
//! 组件只执行规则，不按任务名或模型名推断任何语义。
//!
//! 硬规则：
//! - 原始输出永不丢失；
//! - 多个合法答案保留为集合，不强行选一个；
//! - 无法规范化 → `undetermined`，不落默认值；
//! - 不同任务、不同答案形态、不同规范化规则之间**拒绝比较**（`incomparable`）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod canonicalize;
mod compare;

pub use canonicalize::*;
pub use compare::*;

/// 规范化请求端口标识。
pub const SCHEMA_REQUEST: &str = "atlas.task_answer_request/1";
/// 规范化结果标识。
pub const SCHEMA_ANSWER: &str = "atlas.task_answer/1";
/// 比较请求端口标识。
pub const SCHEMA_COMPARE_REQUEST: &str = "atlas.task_compare_request/1";
/// 比较结果标识。
pub const SCHEMA_COMPARISON: &str = "atlas.task_comparison/1";
