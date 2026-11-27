//! atlas-context-task —— 上下文学习与任务向量（X 系列 X2 裁决的接入）。
//!
//! X2 的裁决是 `组件`：对象是「同一个冻结模型在上下文任务证据改变时，自身内部任务表示与
//! 下一 token 读出的变化」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_CONTEXT_TASK_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_CONTEXT_TASK`]（产物）；
//! - 一个组件 id：`context_task`，四个只读 operation：`context_task.function_vector` /
//!   `context_task.function_vector_effect` / `context_task.induction_score` /
//!   `context_task.icl_shift`；
//! - 一组纯函数（[`mean_activation_difference`] / [`additive_injection`] /
//!   [`linear_readout`] / [`linear_injection_effect`] / [`softmax`] /
//!   [`attention_mass`] / [`induction_closed_form`] / [`logit_margin`] /
//!   [`logit_advantage`] / [`icl_shift`] / [`percentile_interval`] / [`effect_status`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的激活/注意力/logits 见证与声明参数。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不执行真实前向/反向，也不实现真实的 additive 注入执行器。
//! 真实模型激活/注意力/注入 witness ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 三态：`Missing`（必需见证/字段缺失）/ `Undetermined`（数学不适用、前提不成立、CI 含 0）/
//! `NeedsBackend`（需要 L2/L3 激活、注意力或注入 witness）。CI 含 0 时保留点估计，
//! **不把缺失效应填成 0**。线性闭式 `Δr = α W v` 只在声明站点后读出为线性时成立，
//! 不推广到一般非线性模型。与 **J7** `merge.analyze` 的参数 task vector 不混：本 crate 的
//! function vector 是执行激活差，不是参数张量差。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod context_task;
pub mod schema;

pub use context_task::{
    additive_injection, attention_mass, effect_status, evaluate_function_vector,
    evaluate_function_vector_effect, evaluate_icl_shift, evaluate_induction_score,
    function_vector_status, icl_shift, induction_closed_form, linear_injection_effect,
    linear_readout, logit_advantage, logit_margin, mean_activation_difference,
    percentile_interval, softmax, ContextTaskError, ContextTaskReading, ContextTaskRequest,
    KIND, KIND_REQUEST, NON_AUTHORITIES, OPERATIONS, Payload, Reference, Status, Uncertainty,
};

/// 请求端口的载荷标识。
pub const SCHEMA_CONTEXT_TASK_REQUEST: &str = "atlas.context_task_request/1";
/// 上下文体任务读数的 schema 标识。
pub const SCHEMA_CONTEXT_TASK: &str = "atlas.context_task/1";

#[cfg(test)]
mod tests;
