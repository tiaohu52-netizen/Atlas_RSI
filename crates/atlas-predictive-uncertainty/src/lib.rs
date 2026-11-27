//! atlas-predictive-uncertainty —— 模型自身预测分布的不确定度 / 校准（X3 裁决接入）。
//!
//! X3 的对象是「模型对任务 T 的**自身预测分布**」：语义熵（按意义聚类）、认知-偶然分解
//! （BALD / MI = KL 恒等式）、置信度校准（ECE / 可靠性图）与 split-conformal 覆盖。
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_PREDICTIVE_UNCERTAINTY`]（产物）；
//! - 四个 `@effect=read` operation：`predictive_uncertainty.semantic_entropy` /
//!   `predictive_uncertainty.decompose` / `predictive_uncertainty.calibration` /
//!   `predictive_uncertainty.conformal`；
//! - 一组纯函数（[`predictive_uncertainty::entropy`] / [`predictive_uncertainty::softmax`] /
//!   [`predictive_uncertainty::semantic_entropy`] / [`predictive_uncertainty::decompose`] /
//!   [`predictive_uncertainty::ece`] / [`predictive_uncertainty::conformal_threshold`] /
//!   [`predictive_uncertainty::conformal_expected_coverage`] /
//!   [`predictive_uncertainty::prediction_set`] /
//!   [`predictive_uncertainty::semantic_entropy_status`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的采样概率 + 蕴含聚类 id、ensemble 概率 + 权重、置信度 + 标签、
//! 校准集分数。本 crate 不生成采样、不做蕴含聚类、不产 ensemble / 参数后验、不加载模型、
//! 不执行前向。缺这些 backend ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! token 级熵复用既有 `atlas.entropy` 公式作 building block，不重造；本 crate 新增的是
//! 跨采样 / 簇 / ensemble / 标签的复合量。每个读数是 `(value, reference, uncertainty,
//! provenance)` 四元组 + 状态；无标签 ⇒ `Reference::Missing`；无界 ⇒
//! `Uncertainty::Undetermined`；缺 backend ⇒ `Status::NeedsBackend`。
//! synthetic-only 不升级为 `real_evidence`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod predictive_uncertainty;
pub mod schema;

pub use predictive_uncertainty::{
    conformal_expected_coverage, conformal_threshold, decompose, ece, entropy, evaluate_calibration,
    evaluate_conformal, evaluate_decompose, evaluate_semantic_entropy, prediction_set,
    reliability_bins, semantic_entropy, semantic_entropy_status, softmax, Decomposition,
    EnsembleMember, KIND, KIND_REQUEST, NON_AUTHORITIES, OPERATIONS, PredictiveUncertaintyError,
    PredictiveUncertaintyRequest, Reading, Reference, ReliabilityBin, Sample, Status, Uncertainty,
};

/// 请求端口的载荷标识。
pub const SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST: &str = "atlas.predictive_uncertainty_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_PREDICTIVE_UNCERTAINTY: &str = "atlas.predictive_uncertainty/1";

#[cfg(test)]
mod tests;
