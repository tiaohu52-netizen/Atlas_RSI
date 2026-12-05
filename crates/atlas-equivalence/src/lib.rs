//! atlas-equivalence —— 实现等价性与差分/变形测试算术（K 系列 K6 裁决的接入）。
//!
//! K6 的裁决是 `schema`：判定侧有码、生产侧无人；K6 生产 `reference` 与分歧证据。
//! 本 crate 把裁决落成：
//!
//! - 五份 kind：[`schema::SCHEMA_IMPLEMENTATION_EQUIVALENCE`]（声明对象，L0）、
//!   [`schema::SCHEMA_CONDITION_MANIFEST`]（声明对象，L0）、
//!   [`schema::SCHEMA_DIVERGENCE_MEASUREMENT`]（读数产物，L1/L2/L3）、
//!   [`schema::SCHEMA_METAMORPHIC_COVERAGE`]（读数产物，L2）；
//! - 两个 estimator 名：`divergence_metric`（与 `explore.delta` 的 `first_order_difference` 不混）、
//!   `divergence_bootstrap`（与 `numeric_reduction`（K0）、统计类不混；建边四条件之 4）；
//! - 闭式量（前向分歧 / 前向误差 / 覆盖比）由 `crates/atlas-formula/formulas/equivalence.atlas`
//!   定义，生产路径经 `atlas_compute::eval_scalar` 求值；后向残差 / 归因 / bootstrap /
//!   符号检验是本 crate 的判据与循环，不在公式语言里。
//!
//! # 零模型、零 payload
//!
//! 输入是**已给定**的显式输出集 `{(A_i, b_i, x_p,i, x_q,i)}` 与阈值声明。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向，
//! 也不**执行**两条实现路径（执行是 `needs_backend`）。
//!
//! # 诚实边界
//!
//! `reference_kind = absent` 且问跨实现等价 ⇒ `undetermined(reference_missing)`；
//! `κ·u ≥ 1` ⇒ `undetermined(forward_bound_vacuous)`；`N < 20` ⇒ `undetermined(bootstrap_insufficient)`；
//! `eps_eq` 缺失 ⇒ `undetermined(missing_equivalence_margin)`（fd/η/归因仍可读）；
//! CI 横跨等价界 ⇒ `undetermined(ci_straddles_margin)`；`A` 秩亏 ⇒ `undetermined(rank_deficient)`；
//! 零尺度 / 零分母 ⇒ `undetermined(zero_scale)`；condition 不可比 ⇒ `undetermined(condition_not_comparable)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod equivalence;
pub mod schema;

pub use equivalence::{
    divergence_verdict_violations, evaluate_coverage_request, evaluate_divergence,
    evaluate_metamorphic_coverage, CoverageRequest, ConditionManifest, DivergenceMeasurement,
    ImplementationEquivalence, LinearSystem, MetamorphicCoverage, PathDeclaration,
};

/// 实现等价性声明的 schema 标识。
pub const SCHEMA_IMPLEMENTATION_EQUIVALENCE: &str = "atlas.implementation_equivalence/1";
/// condition 清单的 schema 标识。
pub const SCHEMA_CONDITION_MANIFEST: &str = "atlas.condition_manifest/1";
/// 分歧测量产物的 schema 标识。
pub const SCHEMA_DIVERGENCE_MEASUREMENT: &str = "atlas.divergence_measurement/1";
/// 变形覆盖产物的 schema 标识。
pub const SCHEMA_METAMORPHIC_COVERAGE: &str = "atlas.metamorphic_coverage/1";
/// 变形覆盖请求端口的载荷标识。
pub const SCHEMA_COVERAGE_REQUEST: &str = "atlas.metamorphic_coverage_request/1";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum EquivalenceError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个前提不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1/L2 实测的两条实现路径输出。
    NeedsBackend(String),
}

impl EquivalenceError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        EquivalenceError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        EquivalenceError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        EquivalenceError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            EquivalenceError::Missing(reason)
            | EquivalenceError::Undetermined(reason)
            | EquivalenceError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
