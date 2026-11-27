//! 观测计划本体 [`ObservationPlan`] 与作者溯源 [`ObservationProvenance`]。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::node::ObservationNode;
use crate::SCHEMA_OBSERVATION_GRAPH;

/// 观测计划的作者溯源。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationProvenance {
    /// 谁写的（人 / 模型 / 脚本 / 上游组件）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub authored_by: String,
    /// 为什么需要这些观测。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.observation_graph/1`：一组观测节点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationPlan {
    /// schema 标识（必须是 `atlas.observation_graph/1`）。
    pub schema: String,
    /// 计划 id。
    pub id: String,
    /// 被观测的 L0 模型对象 id；可省略（跨模型计划或尚未绑定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 观测节点。
    #[serde(default)]
    pub nodes: Vec<ObservationNode>,
    /// 作者溯源。
    #[serde(default)]
    pub provenance: ObservationProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ObservationPlan {
    /// 空计划（只有 schema 与 id），便于逐步拼装。
    pub fn empty(id: impl Into<String>) -> Self {
        Self {
            schema: SCHEMA_OBSERVATION_GRAPH.to_string(),
            id: id.into(),
            model: None,
            nodes: Vec::new(),
            provenance: ObservationProvenance::default(),
            meta: Map::new(),
        }
    }
}
