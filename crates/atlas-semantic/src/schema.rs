//! Rust-owned schema exports for the semantic family.
//!
//! schema 由本 crate 的 Rust 类型生成；`atlas-registry` 把这批 kind 合并进唯一
//! 契约注册表，因此这里只提供生成与反查，不再维护第二份名单。
//!
//! `atlas.semantic_projection_set/1` 由 `SemanticProjectionSet` 记录承载：`schema`、
//! `run_id` 与 `projections[]` 都在 Rust 类型里声明。它不再是一串裸投影，
//! 因此注册表可以逐字段校验；schema 仍由类型生成，没有手写 JSON。

use schemars::schema_for;
use serde_json::Value;

/// 有真实消费方的顶层语义产物。
pub const SCHEMA_KINDS: [&str; 4] = [
    "semantic_run",
    "semantic_evaluation",
    "semantic_evaluation_inputs",
    "semantic_projection_set",
];

/// kind → schema id 映射。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("semantic_run", crate::SCHEMA_SEMANTIC_RUN),
    ("semantic_evaluation", crate::SCHEMA_SEMANTIC_EVALUATION),
    (
        "semantic_evaluation_inputs",
        crate::SCHEMA_SEMANTIC_EVALUATION_INPUTS,
    ),
    (
        "semantic_projection_set",
        crate::SCHEMA_SEMANTIC_PROJECTION_SET,
    ),
];

/// 从求值器使用的同一批 Rust 类型生成 schema。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "semantic_run" => schema_for!(crate::SemanticRun),
        "semantic_evaluation" => schema_for!(crate::SemanticEvaluation),
        "semantic_evaluation_inputs" => {
            schema_for!(std::collections::BTreeMap<String, crate::SemanticEvaluationInput>)
        }
        "semantic_projection_set" => schema_for!(crate::SemanticProjectionSet),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("semantic schema is JSON serializable"))
}

/// 由 schema id 反查 kind（对照表只有一处来源：`SCHEMA_IDS`）。
pub fn kind_of_schema(id: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, schema)| *schema == id)
        .map(|(kind, _)| *kind)
}
