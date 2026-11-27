//! `atlas.task_*` 的 JSON Schema 生成。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::{
    CanonicalizeRequest, CompareRequest, TaskAnswer, TaskComparison, SCHEMA_ANSWER,
    SCHEMA_COMPARE_REQUEST, SCHEMA_COMPARISON, SCHEMA_REQUEST,
};

/// Persistent CLI/MCP agent task state (`atlas.agent_task/1`).
pub const SCHEMA_AGENT_TASK: &str = "atlas.agent_task/1";

/// Persisted agent task record read by `research_archive` and written by `atlas agent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgentTask {
    /// Contract schema ID (`atlas.agent_task/1`).
    pub schema: String,
    /// Task identifier.
    #[serde(default)]
    pub id: String,
    /// Human-readable research goal.
    #[serde(default)]
    pub goal: String,
    /// Remaining/configured step budget.
    #[serde(default)]
    pub budget: u64,
    /// Recorded steps and attempts.
    #[serde(default)]
    pub steps: Vec<Value>,
    /// Additional task state fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// 可导出的任务契约 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "agent_task",
    "task_answer_request",
    "task_answer",
    "task_compare_request",
    "task_comparison",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("agent_task", SCHEMA_AGENT_TASK),
    ("task_answer_request", SCHEMA_REQUEST),
    ("task_answer", SCHEMA_ANSWER),
    ("task_compare_request", SCHEMA_COMPARE_REQUEST),
    ("task_comparison", SCHEMA_COMPARISON),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "agent_task" => serde_json::to_value(schema_for!(AgentTask)).ok(),
        "task_answer_request" => serde_json::to_value(schema_for!(CanonicalizeRequest)).ok(),
        "task_answer" => serde_json::to_value(schema_for!(TaskAnswer)).ok(),
        "task_comparison" => serde_json::to_value(schema_for!(TaskComparison)).ok(),
        "task_compare_request" => serde_json::to_value(schema_for!(CompareRequest)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
