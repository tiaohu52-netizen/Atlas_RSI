//! 任务级答案比较。跨任务、跨形态、跨规范化规则一律拒绝比较。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{TaskAnswer, SCHEMA_COMPARISON};

/// 比较请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompareRequest {
    /// 左侧答案。
    pub left: TaskAnswer,
    /// 右侧答案。
    pub right: TaskAnswer,
}

/// 比较结果。`status`：`same` / `different` / `incomparable` / `undetermined`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskComparison {
    /// 契约标识。
    pub schema: String,
    /// 比较状态。
    pub status: String,
    /// 原因（`incomparable` / `undetermined` 时必填）。
    pub reason: String,
    /// 左侧规范答案集合。
    pub left: Vec<String>,
    /// 右侧规范答案集合。
    pub right: Vec<String>,
    /// 两侧共有项。
    pub shared: Vec<String>,
}

fn set_of(values: &[String]) -> std::collections::BTreeSet<String> {
    values.iter().cloned().collect()
}

/// `task.compare` 的实现体。
pub fn compare(request: &CompareRequest) -> TaskComparison {
    let left_set = set_of(&request.left.canonical);
    let right_set = set_of(&request.right.canonical);

    let incomparable = |reason: String| TaskComparison {
        schema: SCHEMA_COMPARISON.into(),
        status: "incomparable".into(),
        reason,
        left: left_set.iter().cloned().collect(),
        right: right_set.iter().cloned().collect(),
        shared: Vec::new(),
    };

    if request.left.task != request.right.task {
        return incomparable(format!(
            "任务不同（`{}` vs `{}`），不能直接对齐答案",
            request.left.task, request.right.task
        ));
    }
    if request.left.answer_form != request.right.answer_form {
        return incomparable(format!(
            "答案形态不同（`{}` vs `{}`）",
            request.left.answer_form, request.right.answer_form
        ));
    }
    if request.left.normalization_rule != request.right.normalization_rule {
        return incomparable(format!(
            "规范化规则不同（`{}` vs `{}`），不能静默对齐",
            request.left.normalization_rule, request.right.normalization_rule
        ));
    }
    if request.left.status != "ok" || request.right.status != "ok" {
        return TaskComparison {
            schema: SCHEMA_COMPARISON.into(),
            status: "undetermined".into(),
            reason: format!(
                "至少一侧不是唯一答案（left={}, right={}）",
                request.left.status, request.right.status
            ),
            left: left_set.iter().cloned().collect(),
            right: right_set.iter().cloned().collect(),
            shared: Vec::new(),
        };
    }

    let shared: Vec<String> = left_set.intersection(&right_set).cloned().collect();
    let status = if left_set == right_set {
        "same"
    } else if shared.is_empty() {
        "different"
    } else {
        "undetermined"
    };
    TaskComparison {
        schema: SCHEMA_COMPARISON.into(),
        status: status.into(),
        reason: if status == "undetermined" {
            "两侧答案集合部分重叠，不能判定为同一答案".into()
        } else {
            String::new()
        },
        left: left_set.iter().cloned().collect(),
        right: right_set.iter().cloned().collect(),
        shared,
    }
}

#[cfg(test)]
mod tests;
