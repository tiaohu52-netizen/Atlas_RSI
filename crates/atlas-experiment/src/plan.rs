//! 实验定义与预注册计划。
//!
//! `define` 只把声明规范化成计划（不判断好坏）；`plan` 追加结构校验：
//! 缺留出切分、缺负对照、主统计量不唯一、缺成功/失败判据等都会被点名，
//! 但**问题定义本身不因缺后端而消失**——只把状态降为 `needs_backend`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_PLAN};

/// 模型与访问模式声明。`access` 是开放词表（weights / activations / gradients /
/// native / state / black_box / …），本组件不按名字推断能力。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelAccess {
    /// 模型标识；由调用方给出，Atlas 不猜。
    pub model: String,
    /// 声明的访问模式（开放词表）。
    #[serde(default)]
    pub access: Vec<String>,
    /// 执行后端标识；未接后端时保持缺省。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// 调用方声明的缺失能力（本组件不补齐、不缩写）。
    #[serde(default)]
    pub missing_capabilities: Vec<String>,
}

/// 数据切分。`held_out` 是显式布尔，避免按名字（test/eval）猜用途。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Split {
    /// 切分名（数据声明，开放）。
    pub name: String,
    /// 是否为留出集。
    pub held_out: bool,
    /// 角色说明（开放词表）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// 成员或选择规则说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 一条实验臂（基线、干预或负对照）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Arm {
    /// 臂 id，在计划内唯一。
    pub id: String,
    /// 臂类型（开放词表：baseline / intervention / control / …）。
    pub kind: String,
    /// 实现说明（输入、干预目标或配对方式）。
    pub description: String,
    /// 若本臂是负对照，指向它对照的实验臂 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_of: Option<String>,
    /// 该臂的前向成本；未知时保持 `None`（记 missing，不补 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_forwards: Option<f64>,
}

/// 样本量声明。`basis` 是声明依据（功效分析、经验或预算），不由本组件推断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SamplePlan {
    /// 样本单位（batch / prompt / pair / …，开放）。
    pub unit: String,
    /// 预先声明的样本量；未知时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned: Option<u64>,
    /// 样本量依据说明；缺省即 missing。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
    /// 随机化种子。
    pub seed: u64,
}

/// 统计量声明。`role` 是开放词表；预注册复核只要求 `primary` 恰好一条。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Statistic {
    /// 统计量名。
    pub name: String,
    /// 角色（primary / secondary / …）。
    pub role: String,
    /// 单位（若该统计量有单位）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// 实验定义：问题、候选解释、访问模式、切分、臂、负对照、样本与判据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentDefinition {
    /// 计划 id。
    pub id: String,
    /// 被检验的问题。
    pub question: String,
    /// 候选解释；空列表意味着没有可反驳对象。
    #[serde(default)]
    pub candidates: Vec<String>,
    /// 目标效应声明（由调用方给出；本组件不估计、不推断）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_effect: Option<String>,
    /// 模型与访问模式。
    pub model: ModelAccess,
    /// 数据切分。
    #[serde(default)]
    pub splits: Vec<Split>,
    /// 实验臂。
    #[serde(default)]
    pub arms: Vec<Arm>,
    /// 必需的负对照臂 id（声明数据，不是 Rust 常量）。
    #[serde(default)]
    pub negative_controls: Vec<String>,
    /// 样本量。
    pub sample: SamplePlan,
    /// 统计量。
    #[serde(default)]
    pub statistics: Vec<Statistic>,
    /// 停止规则。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping_rule: Option<String>,
    /// 预注册的成功判据（声明数据）。
    #[serde(default)]
    pub success_criteria: Vec<String>,
    /// 预注册的失败判据（声明数据）。
    #[serde(default)]
    pub failure_criteria: Vec<String>,
}

/// 计划中的一条问题（点名路径、原因与解锁条件）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanIssue {
    /// 机器可读代码。
    pub code: String,
    /// 字段路径。
    pub path: String,
    /// 说明。
    pub message: String,
    /// 解锁条件。
    pub unlock: String,
}

/// 预注册计划。`execution` 恒为 `not_started`；本组件不执行模型。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentPlan {
    /// 契约标识。
    pub schema: String,
    /// 原始定义（不删字段、不改词表）。
    pub definition: ExperimentDefinition,
    /// `defined` / `needs_backend` / `invalid`。
    pub status: String,
    /// 执行状态，固定 `not_started`。
    pub execution: String,
    /// 结构问题清单。
    #[serde(default)]
    pub issues: Vec<PlanIssue>,
}

impl ExperimentDefinition {
    /// `experiment.define`：只规范化成计划，不做质量判断。
    pub fn define(self) -> ExperimentPlan {
        ExperimentPlan {
            schema: SCHEMA_PLAN.into(),
            definition: self,
            status: "defined".into(),
            execution: "not_started".into(),
            issues: Vec::new(),
        }
    }
}

fn issue(code: &str, path: &str, message: &str, unlock: &str) -> PlanIssue {
    PlanIssue {
        code: code.into(),
        path: path.into(),
        message: message.into(),
        unlock: unlock.into(),
    }
}

impl ExperimentPlan {
    /// `experiment.plan`：在定义上追加结构校验；缺后端只降状态，不删定义。
    pub fn plan(definition: ExperimentDefinition) -> Self {
        let mut issues = Vec::new();

        if definition.question.trim().is_empty() {
            issues.push(issue(
                "no_question",
                "definition.question",
                "计划没有可检验的问题",
                "声明一个可被证据反驳的问题",
            ));
        }
        if definition.candidates.is_empty() {
            issues.push(issue(
                "no_candidates",
                "definition.candidates",
                "没有候选解释，计划无法反驳任何东西",
                "至少声明一个候选解释（可以是 `unknown` 占位）",
            ));
        }
        if definition.splits.len() < 2 {
            issues.push(issue(
                "no_split",
                "definition.splits",
                "至少需要一个非留出切分与一个留出切分",
                "声明 calibration/held-out（或等价的两段切分）",
            ));
        } else {
            if !definition.splits.iter().any(|s| s.held_out) {
                issues.push(issue(
                    "no_held_out",
                    "definition.splits",
                    "没有任何切分被标记为留出",
                    "把留出切分的 `held_out` 置为 true",
                ));
            }
            if !definition.splits.iter().any(|s| !s.held_out) {
                issues.push(issue(
                    "no_calibration",
                    "definition.splits",
                    "没有任何非留出切分",
                    "声明用于校准/选择的切分",
                ));
            }
        }
        if definition.arms.is_empty() {
            issues.push(issue(
                "no_arms",
                "definition.arms",
                "没有实验臂",
                "声明基线、干预或对照臂",
            ));
        }
        if definition.negative_controls.is_empty() {
            issues.push(issue(
                "no_negative_controls",
                "definition.negative_controls",
                "没有负对照；此时任何差异都不能排除仪器或输入本身",
                "声明至少一个负对照臂 id（no-op、错位、乱序、反向 donor…）",
            ));
        }
        let arm_ids: Vec<&str> = definition.arms.iter().map(|a| a.id.as_str()).collect();
        for control in &definition.negative_controls {
            if !arm_ids.contains(&control.as_str()) {
                issues.push(issue(
                    "unknown_control",
                    "definition.negative_controls",
                    &format!("负对照 `{control}` 不在 arms 中"),
                    "把该 id 加进 arms 并声明它对照的实验臂",
                ));
            } else if definition
                .arms
                .iter()
                .find(|a| a.id == *control)
                .and_then(|a| a.control_of.as_ref())
                .is_none()
            {
                issues.push(issue(
                    "control_not_marked",
                    "definition.arms",
                    &format!("臂 `{control}` 被列为负对照但没有 `control_of`"),
                    "声明它对照的目标臂 id",
                ));
            }
        }
        let primary = definition
            .statistics
            .iter()
            .filter(|s| s.role == "primary")
            .count();
        if primary != 1 {
            issues.push(issue(
                "primary_statistic_count",
                "definition.statistics",
                &format!("预注册要求恰好一个 primary 统计量，实际 {primary} 个"),
                "把主统计量与次要统计量分开声明",
            ));
        }
        if definition.success_criteria.is_empty() {
            issues.push(issue(
                "no_success_criteria",
                "definition.success_criteria",
                "没有预注册的成功判据",
                "声明执行前固定的成功条件",
            ));
        }
        if definition.failure_criteria.is_empty() {
            issues.push(issue(
                "no_failure_criteria",
                "definition.failure_criteria",
                "没有预注册的失败判据",
                "声明执行前固定的失败/反驳条件",
            ));
        }
        if definition.model.access.is_empty() {
            issues.push(issue(
                "needs_backend",
                "definition.model.access",
                "没有声明访问模式，无法判断本计划可执行到哪一步",
                "声明访问模式（weights / activations / native / black_box…）",
            ));
        }

        let invalid = issues.iter().any(|i| i.code != "needs_backend");
        let status = if invalid {
            "invalid"
        } else if issues.iter().any(|i| i.code == "needs_backend") {
            "needs_backend"
        } else {
            "defined"
        };
        Self {
            schema: SCHEMA_PLAN.into(),
            definition,
            status: status.into(),
            execution: "not_started".into(),
            issues,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests_support;

#[cfg(test)]
mod tests;
