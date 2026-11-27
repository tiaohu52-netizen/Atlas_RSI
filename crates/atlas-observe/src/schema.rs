//! 观测契约的 JSON Schema 生成。
//!
//! 与其它 family 一样，schema 的唯一源头是 Rust 类型（`schemars`），
//! 不手写 schema 文件；注册表通过 [`schema_of`] 取用，落盘由 `atlas schema` 负责。
//!
//! 两种 kind：
//!
//! | kind | schema |
//! | --- | --- |
//! | `observation_graph` | `atlas.observation_graph/1` |
//! | `observation` | `atlas.observation/1` |

use schemars::schema_for;
use serde_json::Value;

use crate::observation::Observation;
use crate::plan::ObservationPlan;
use crate::{SCHEMA_OBSERVATION, SCHEMA_OBSERVATION_GRAPH};

/// 本 crate 产出的 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["observation_graph", "observation"];

/// kind ↔ schema id 对照表；与 [`SCHEMA_KINDS`] 同序。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("observation_graph", SCHEMA_OBSERVATION_GRAPH),
    ("observation", SCHEMA_OBSERVATION),
];

/// 由产物里的 `schema` 标识反查 kind；未知标识返回 `None`。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 按 kind 生成 JSON Schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "observation_graph" => serde_json::to_value(schema_for!(ObservationPlan)).ok(),
        "observation" => serde_json::to_value(schema_for!(Observation)).ok(),
        _ => None,
    }
}

/// 落盘文件名（与 `schemas/` 目录一致）。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
