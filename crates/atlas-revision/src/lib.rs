//! atlas-revision —— 信念修正与合流（M 系列 M13 裁决的接入）。
//!
//! M13 的裁决是 `组件`：对象是「新证据进来后旧结论怎么改」——AGM 修正算子、
//! Darwiche–Pearl 递归、tier-leximax 最大一致子集与合流判定。`envelope.revalidate`
//! 与 `session.revalidate` 只做重新校验，不做修正算子；本 crate 补这一段。
//!
//! - 两份 kind：[`schema::SCHEMA_REVISION_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_REVISION_AGM`] / [`schema::SCHEMA_REVISION_CONSISTENT`]（产物）；
//! - 三个 operation：`revision.agm` / `revision.leximax` / `revision.maxconsistent`；
//! - 一组纯函数（[`revision::evaluate_agm`] / [`revision::evaluate_consistent`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的原子名册、承诺公式、层级与证据公式。本 crate 不读任何模型
//! payload，不加载任何模型，不假设命题逻辑之外的语法。真实模型知识库 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 原子是**不透明的测量 token**，名册由调用方声明；无推断出的原子、无默认原子。
//! 未声明层级的承诺**永远不被排序**（该项 `undetermined`）；预算没有默认值，
//! 超限 ⇒ `needs_backend` 并附已达枚举数，不静默截断。修正结果是**建议**，不是事实。
//! 矛盾公式集按 AGM 公设处理（成功、一致、 vacuity、包含、外延），不静默平滑。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod revision;
pub mod schema;

pub use revision::{
    evaluate_agm, evaluate_consistent, AgmReading, BudgetDecl, CommitmentDecl, ConsistentReading,
    EvidenceDecl, Formula, Postulates, RevisionError, RevisionRequest, Worlds,
};

/// 请求端口的载荷标识。
pub const SCHEMA_REVISION_REQUEST: &str = "atlas.revision_request/1";
/// AGM 修正读数的 schema 标识。
pub const SCHEMA_REVISION_AGM: &str = "atlas.revision_agm/1";
/// 最大一致子集读数的 schema 标识。
pub const SCHEMA_REVISION_CONSISTENT: &str = "atlas.revision_consistent/1";

#[cfg(test)]
mod tests;
