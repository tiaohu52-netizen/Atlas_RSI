//! atlas-check —— atlas 引擎的**三层产出闸**（PROTOCOL.md §3）。
//!
//! # 三层各管一段
//!
//! 1. **契约层**：用 atlas-core / atlas-prescribe 生成的 JSON Schema 校验产物。
//!    schema 的唯一源头是 `schemars` 从类型生成 —— 本 crate **不产出任何手写 schema 文件**。
//! 2. **语义 lint 层**：schema 表达不了的规则（跨字段一致性、引用完整性、零尺寸、NaN/Inf）。
//! 3. **产物反推层**：从**产物本身**重新算不变量，不采信生成时的中间状态。
//!
//! # 为什么分三层
//!
//! schema 只能表达「一个字段长什么样」，表达不了「字段之间要一致」：
//! labels 与 shape 对不对得上、边指向的实例在不在、声明的层数与实际实例对不对得上 ——
//! 这些都是跨字段规则，只能在语义层写。
//!
//! 第三层防的是另一类事故：生成器声称「我算过了」。
//! 产物里的数字必须能被**独立复算** —— 否则「生成时是对的」与「产物是对的」之间没有链条。
//! 所以第三层只信产物里的字节与坐标，不信任何生成时写进去的中间状态。
//!
//! # 消息是契约
//!
//! 每条违规消息同时含**数值阈值**与**修法动词**，统一由 [`format_message`] 构造。
//! 消息要能直接指导人改产物 —— 只说「不合法」的消息在 CI 里等于噪声。
//!
//! # 降级不崩
//!
//! 契约层缺依赖（没开 `contract` feature）或 schema 生成失败时，
//! **明确告警并继续**：该检查项标为不通过并写明降级原因，不崩、也不假装通过。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod array;
mod contract;
pub mod cooperative_edit;
mod loop_efficiency;
pub mod cooperative_patch;
pub mod resident_boundary;
mod detect;
mod engine;
mod killrate;
mod model_edit;
mod report;
mod rules;
#[cfg(test)]
mod tests;

pub use detect::detect_kind;
pub use engine::{
    check_artifact, check_artifact_auto, check_artifact_json, check_artifact_with_context,
    operation_spec_from_manifest, CatalogContext,
};
pub use killrate::measure_rule_killrate;
pub use model_edit::check_stored_model_edit;
pub use report::{
    entry_label, failure_message, format_message, report_label, violation, CheckEntry, CheckReport,
    Rule, Violation, UNVERIFIED_SUFFIX, KIND_ANY, KIND_BUNDLE, KIND_MODEL_MANIFEST,
    KIND_PROTOCOL, KIND_SCENE, KIND_SNAPSHOT, KIND_UNKNOWN,
};
pub use rules::{
    check_bundle, infer_rules, lint_rules, rule_by_id, rules, rules_for_kind, BundleArtifactReport,
    BundleReport,
};
