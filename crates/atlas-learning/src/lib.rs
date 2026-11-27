//! atlas-learning —— 学习理论界的可算化（K 系列 K8 裁决的接入）。
//!
//! K8 的裁决是 `schema`：12 个界公式 + 可算性三级分级 + 界 vs 实测差距登记；
//! 公式数据 + kind/estimator 注册，无新执行体。本 crate 把裁决落成：
//!
//! - 三份 kind：[`schema::SCHEMA_GENERALIZATION_BOUND`]（界读数产物，L2）、
//!   [`schema::SCHEMA_COMPUTABILITY_GRADE`]（可算性分级产物，L2）、
//!   [`schema::SCHEMA_BOUND_GAP`]（界 vs 实测差距产物，L3）；
//! - 一个 estimator 名 `generalization_bound`（与 `numeric_reduction`（K0）、
//!   统计类、`variance_decomposition` 不混；建边四条件之 4）；
//! - 12 条界公式登记在 `crates/atlas-formula/formulas/learn.atlas`。
//!
//! # 零模型、零 payload
//!
//! 输入只有参数量/维数/样本量/位宽等**声明**。本 crate 不读 safetensors/GGUF payload，
//! 不加载任何模型，不执行前向/反向/训练，也不**执行**任何学习算法
//! （执行是 `needs_backend`）。
//!
//! # 诚实边界
//!
//! 界是 L2、测量是 L1，**分槽登记**；界空泛时如实标 `vacuous`（不丢弃读数）；
//! 实测差 > 界 ⇒ `undetermined(bound_violated)`（保留两侧数值）；
//! `d_vc > 2n`、`kl = ∞`、`λ = 0`、`β_TV > 1`、`M < 2` 各有独立的 `undetermined`/`missing` 原因。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod learning;
pub mod schema;

pub use learning::{
    evaluate_bound, evaluate_gap, evaluate_gap_request, evaluate_grade, BoundFamily, BoundGap,
    BoundGapRequest, BoundRequest, ComputabilityGrade, ComputabilityGradeRequest,
    GeneralizationBound, Grade,
};

/// 界读数产物的 schema 标识。
pub const SCHEMA_GENERALIZATION_BOUND: &str = "atlas.generalization_bound/1";
/// 可算性分级产物的 schema 标识。
pub const SCHEMA_COMPUTABILITY_GRADE: &str = "atlas.computability_grade/1";
/// 界 vs 实测差距产物的 schema 标识。
pub const SCHEMA_BOUND_GAP: &str = "atlas.bound_gap/1";
/// 界请求端口的载荷标识。
pub const SCHEMA_BOUND_REQUEST: &str = "atlas.generalization_bound_request/1";
/// 可算性分级请求端口的载荷标识。
pub const SCHEMA_COMPUTABILITY_GRADE_REQUEST: &str = "atlas.computability_grade_request/1";
/// 界差距请求端口的载荷标识。
pub const SCHEMA_BOUND_GAP_REQUEST: &str = "atlas.bound_gap_request/1";

/// 泛化界的 estimator 名（与统计类、算术类 estimator 不混）。
pub const ESTIMATOR_GENERALIZATION_BOUND: &str = "generalization_bound";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum LearningError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个定理条件不成立，已算出的部分仍保留）。
    Undetermined(String),
    /// 需要 L1 数据 / L2 前向 / L5 训练产物。
    NeedsBackend(String),
}

impl LearningError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LearningError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LearningError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LearningError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            LearningError::Missing(reason)
            | LearningError::Undetermined(reason)
            | LearningError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
