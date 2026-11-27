//! Quality-control inputs, seven diagnostic states, and the public contract.
//!
//! 本模块定义「外部证据长什么样」与 QC 结果的 wire 形状；校验函数在私有
//! 子模块 `validation` 里，派生算术在 `qc` 与 `project` 里。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SemanticIdentity;

/// 一处可修复的输入缺陷。
///
/// `code` 是稳定词表，调用方按它分支；`path` 指向 JSON 里的位置；
/// `unlock` 说明补什么证据才能继续，而不是一句「失败」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Repair {
    /// 稳定缺陷码。
    pub code: String,
    /// JSON 风格的位置。
    pub path: String,
    /// 解除该缺口所需的外部证据。
    pub unlock: String,
}

/// 由版本化人类词表声明的期望关系，绝不从最大分数倒推。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticExpectation {
    /// 开放的期望种类。
    pub kind: String,
    /// 左侧候选名。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<String>,
    /// 右侧候选名；若期望的是对照关系。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<String>,
    /// `present`、`ordered`、`left_gt_right`、`left_eq_right` 或其它外部关系。
    pub relation: String,
    /// 期望在版本化词表中的来源。
    pub source: String,
    /// 开放补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 对同一个语义量的独立重放。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticReplay {
    /// 独立重放来源。
    pub source: String,
    /// 当前 observation 的全部身份面。
    pub identity: SemanticIdentity,
    /// 候选分数读数。
    pub scores: BTreeMap<String, f64>,
    /// 观测到的有向 `left-right` 差值，键为 `left|right`。
    #[serde(default)]
    pub differences: BTreeMap<String, f64>,
    /// 外部重放容差。
    pub tolerance: f64,
}

/// 外部实测的干预响应，不是本地推断的干预。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticCounterfactual {
    /// 实测执行来源。
    pub source: String,
    /// 当前 observation 身份，含 pathway 与 variable。
    pub identity: SemanticIdentity,
    /// 外部是否校验过执行身份与有效性。
    pub execution_validated: bool,
    /// 干预前分数。
    pub baseline: BTreeMap<String, f64>,
    /// 干预后分数。
    pub intervention: BTreeMap<String, f64>,
    /// 实测有向差值 `left-right`，键为 `left|right`。
    #[serde(default)]
    pub differences: BTreeMap<String, f64>,
}

/// 身份匹配的历史语义量（训练前 / 另一个 checkpoint）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticBaseline {
    /// 历史量来源。
    pub source: String,
    /// 历史来源回显的当前 observation 身份。
    pub identity: SemanticIdentity,
    /// 对齐后的历史分数；Rust 绝不拿参照标签的分数顶替。
    pub scores: BTreeMap<String, f64>,
}

/// 外部声明的 family 成员与实际观测子集。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FamilyEvidence {
    /// 人类词表中的 family 名。
    pub name: String,
    /// 声明的全部成员 id。
    pub member_ids: Vec<String>,
    /// 其中实际观测到的唯一子集。
    pub observed_ids: Vec<String>,
    /// 可选的 family 定义来源。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// 可选门限。没有门限时只报算术，不给覆盖裁定。
///
/// 两个 `tolerance` 字段不是「显著性阈值」：它们是 f64 恒等比较的舍入窗口
/// （缺省 `1e-12`，判「和是否等于 1」「两个分数谁大」）。五个 `Option` 字段才是判定阈值，
/// `None` 表示该维度**没有裁定**，不是默认通过。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticThresholds {
    /// 通用浮点容差（舍入窗口，缺省 `1e-12`）。
    #[serde(default = "default_tolerance")]
    pub tolerance: f64,
    /// 候选分数关系容差（舍入窗口，缺省 `1e-12`）。
    #[serde(default = "default_tolerance")]
    pub score_tolerance: f64,
    /// 最小 support 计数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support_cut: Option<u64>,
    /// 最小 family 观测比例，[0, 1]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_family_coverage: Option<f64>,
    /// 候选集合解释的最小质量比例，[0, 1]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_min: Option<f64>,
    /// 归一化候选熵上限，[0, 1]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_max: Option<f64>,
    /// 外部实测 residual 质量上限，[0, 1]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_max: Option<f64>,
}

impl Default for SemanticThresholds {
    fn default() -> Self {
        Self {
            tolerance: default_tolerance(),
            score_tolerance: default_tolerance(),
            support_cut: None,
            required_family_coverage: None,
            coverage_min: None,
            entropy_max: None,
            residual_max: None,
        }
    }
}

/// 浮点恒等检查的舍入窗口；不是显著性阈值。
const FLOAT_EPSILON: f64 = 1e-12;

fn default_tolerance() -> f64 {
    FLOAT_EPSILON
}

/// 缺失的结构证据；这不是零效应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticMissing {
    /// 稳定缺陷码。
    pub code: String,
    /// JSON 风格的位置。
    pub path: String,
    /// 解除该缺口所需的证据。
    pub unlock: String,
}

/// QC 状态，绝不是对隐藏状态的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SemanticStatus {
    /// 请求的算术已完成；单项 `passed` 仍可能为 false。
    Ok,
    /// 核心投影测量是部分的，例如 residual 未测。
    Partial,
    /// 没有提供该维度的可选质量证据。
    Missing,
    /// 需要外部执行 / 测量后才能判定。
    NeedsBackend,
    /// 声明的证据与 observation 不一致。
    Error,
}

/// 一个质量维度的状态与派生值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Diagnostic {
    /// 稳定维度键。
    pub key: String,
    /// 仅这一维的证据状态。
    pub status: SemanticStatus,
    /// 该维度派生出的标量（若有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 该维度的开放细节。
    #[serde(default)]
    pub data: Map<String, Value>,
    /// 仍缺的证据；缺失不是零。
    #[serde(default)]
    pub missing: Vec<SemanticMissing>,
}

/// 一个 observation 的质量控制汇总，不含语义裁决。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticEvaluation {
    /// `atlas.semantic_evaluation/1`。
    pub schema: String,
    /// 源 run id。
    pub run_id: String,
    /// 源 observation id。
    pub observation_id: String,
    /// 聚合 QC 状态，不是语义正确性裁决。
    pub status: SemanticStatus,
    /// 版本化共享人类词表。
    pub vocabulary: String,
    /// 外部输入 support 计数。
    pub support_n: u64,
    /// 七个质量维度。
    pub diagnostics: Vec<Diagnostic>,
    /// 开放来源元数据。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl SemanticEvaluation {
    /// 按维度键读取一个诊断。
    pub fn diagnostic(&self, key: &str) -> Option<&Diagnostic> {
        self.diagnostics
            .iter()
            .find(|diagnostic| diagnostic.key == key)
    }
}

/// 一个 observation 的质量控制证据。
///
/// 所有字段都可缺省；缺省意味着「没有这项证据」，不是「零」。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticEvaluationInput {
    /// 版本化词表声明的期望。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expectation: Option<SemanticExpectation>,
    /// 独立重放。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay: Option<SemanticReplay>,
    /// 外部实测干预响应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterfactual: Option<SemanticCounterfactual>,
    /// 身份匹配的历史观测。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<SemanticBaseline>,
    /// 声明的 family 全集与观测子集。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<FamilyEvidence>,
    /// 候选集合之外的实测 residual 质量，[0, 1]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_mass: Option<f64>,
    /// 跨 checkpoint 共享词表对齐是否已检查。
    #[serde(default)]
    pub alignment_assessed: bool,
    /// 可选数值门限。
    #[serde(default)]
    pub thresholds: SemanticThresholds,
    /// 开放元数据。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

mod validation;

pub use validation::{evaluation_input_violations, semantic_violations};
