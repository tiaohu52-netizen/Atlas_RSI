//! 执行后协议复核。
//!
//! 复核只回答一件事：**实际记录是否仍然符合预注册计划**。
//! 它不做显著性判断，也绝不把「协议合规」升级成「结论成立」——
//! `conclusion` 固定为 `undetermined`，原因显式写出。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{ExperimentPlan, SCHEMA_EXECUTION, SCHEMA_REVIEW};

/// 一条实际执行记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutionRecord {
    /// 对应的实验臂 id。
    pub arm_id: String,
    /// 该记录报告的是哪个统计量。
    pub statistic: String,
    /// 实际样本数。
    pub samples: u64,
    /// 实际随机化种子。
    pub seed: u64,
    /// 统计量值；取不到时为 `None`（记 missing，不补 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// 实际执行集合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutionSet {
    /// 执行记录。
    #[serde(default)]
    pub executed: Vec<ExecutionRecord>,
    /// 调用方声明「本次报告了哪些统计量」，用于发现事后改端点。
    #[serde(default)]
    pub reported_statistics: Vec<String>,
}

/// 一条复核项。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReviewCheck {
    /// 检查 id。
    pub id: String,
    /// `ok` / `violated` / `undetermined` / `missing`。
    pub status: String,
    /// 说明。
    pub detail: String,
}

/// 复核产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentReview {
    /// 契约标识。
    pub schema: String,
    /// 被复核的计划 id。
    pub plan_id: String,
    /// 协议状态：`valid` / `invalid` / `undetermined`。
    pub protocol: String,
    /// 逐项检查。
    #[serde(default)]
    pub checks: Vec<ReviewCheck>,
    /// 结论状态，固定 `undetermined`。
    pub conclusion: String,
    /// 结论为何不能更强。
    pub conclusion_reason: String,
}

fn check(id: &str, status: &str, detail: impl Into<String>) -> ReviewCheck {
    ReviewCheck {
        id: id.into(),
        status: status.into(),
        detail: detail.into(),
    }
}

/// `experiment.review`：把执行记录与预注册计划逐项对齐。
pub fn review(plan: &ExperimentPlan, execution: &ExecutionSet) -> ExperimentReview {
    let mut checks = Vec::new();
    let definition = &plan.definition;

    if plan.status == "invalid" {
        checks.push(check(
            "plan_valid",
            "violated",
            format!("计划本身无效：{} 条结构问题", plan.issues.len()),
        ));
    } else {
        checks.push(check("plan_valid", "ok", "计划结构通过预注册校验"));
    }

    let executed_arms: Vec<&str> = execution
        .executed
        .iter()
        .map(|r| r.arm_id.as_str())
        .collect();
    for control in &definition.negative_controls {
        if executed_arms.contains(&control.as_str()) {
            checks.push(check(
                "control_present",
                "ok",
                format!("负对照 `{control}` 已执行"),
            ));
        } else {
            checks.push(check(
                "control_present",
                "violated",
                format!("负对照 `{control}` 没有执行记录"),
            ));
        }
    }

    let declared: Vec<&str> = definition
        .statistics
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    let mut post_hoc: Vec<&str> = execution
        .reported_statistics
        .iter()
        .map(String::as_str)
        .filter(|name| !declared.contains(name))
        .collect();
    post_hoc.sort_unstable();
    post_hoc.dedup();
    if post_hoc.is_empty() {
        checks.push(check("no_post_hoc_endpoint", "ok", "没有计划外统计量"));
    } else {
        checks.push(check(
            "no_post_hoc_endpoint",
            "violated",
            format!("报告了计划外统计量：{}", post_hoc.join(", ")),
        ));
    }

    let primary: Vec<&str> = definition
        .statistics
        .iter()
        .filter(|s| s.role == "primary")
        .map(|s| s.name.as_str())
        .collect();
    if primary.len() == 1 {
        let name = primary[0];
        let records: Vec<&ExecutionRecord> =
            execution.executed.iter().filter(|r| r.statistic == name).collect();
        if records.is_empty() {
            checks.push(check(
                "primary_measured",
                "undetermined",
                format!("主统计量 `{name}` 没有执行记录"),
            ));
        } else if records.iter().any(|r| r.value.is_none()) {
            checks.push(check(
                "primary_measured",
                "missing",
                format!("主统计量 `{name}` 有记录但取不到值"),
            ));
        } else {
            checks.push(check("primary_measured", "ok", "主统计量已记录"));
        }
    } else {
        checks.push(check(
            "primary_measured",
            "undetermined",
            format!("主统计量数量为 {}，无法定位", primary.len()),
        ));
    }

    match definition.sample.planned {
        Some(planned) => {
            let short: Vec<&ExecutionRecord> = execution
                .executed
                .iter()
                .filter(|r| r.samples < planned)
                .collect();
            if short.is_empty() {
                checks.push(check("sample_size", "ok", "每条记录达到预注册样本量"));
            } else {
                checks.push(check(
                    "sample_size",
                    "undetermined",
                    format!("{} 条记录低于预注册样本量 {planned}", short.len()),
                ));
            }
        }
        None => checks.push(check(
            "sample_size",
            "missing",
            "计划没有声明样本量，无法判断是否足够",
        )),
    }

    let mismatched: Vec<&ExecutionRecord> = execution
        .executed
        .iter()
        .filter(|r| r.seed != definition.sample.seed)
        .collect();
    if mismatched.is_empty() {
        checks.push(check("seed", "ok", "执行种子与预注册一致"));
    } else {
        checks.push(check(
            "seed",
            "violated",
            format!("{} 条记录的种子与预注册不一致", mismatched.len()),
        ));
    }

    let unknown_arms: Vec<&str> = executed_arms
        .iter()
        .copied()
        .filter(|id| !definition.arms.iter().any(|a| a.id == *id))
        .collect();
    if unknown_arms.is_empty() {
        checks.push(check("arm_known", "ok", "所有执行臂都在计划内"));
    } else {
        checks.push(check(
            "arm_known",
            "violated",
            format!("执行了计划外臂：{}", unknown_arms.join(", ")),
        ));
    }

    let protocol = if checks.iter().any(|c| c.status == "violated") {
        "invalid"
    } else if checks
        .iter()
        .any(|c| c.status == "undetermined" || c.status == "missing")
    {
        "undetermined"
    } else {
        "valid"
    };

    ExperimentReview {
        schema: SCHEMA_REVIEW.into(),
        plan_id: definition.id.clone(),
        protocol: protocol.into(),
        checks,
        conclusion: "undetermined".into(),
        conclusion_reason: "本组件只复核协议一致性；结论是否成立需要按计划声明的统计量在后端执行后单独判定，不能由「合规」推出".into(),
    }
}

/// 执行集合的契约标识。
pub fn execution_schema() -> &'static str {
    SCHEMA_EXECUTION
}

#[cfg(test)]
mod tests;
