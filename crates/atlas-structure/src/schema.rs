//! 本 crate 所有契约 kind 的注册面（照 `atlas-role/src/schema.rs` 的形状）。
//!
//! **为什么 schema 由类型生成、并且只有这一份**：`schemas/` 是快照，注册表是生成器；
//! Python 侧要从 `atlas schema --all` 取契约（PY-7），所以 kind ↔ schema id 的对照表
//! 必须长在拥有类型的 crate 里。别处再抄一份就会漂——漂了产物就被判成 `unknown` 并降级，
//! 而降级会把「没校验」伪装成「跑过了」。

use schemars::schema_for;
use serde_json::Value;

use crate::graph::ModelGraph;
use crate::canonical::{CompareResult, GraphPairRequest};
use crate::{
    EquationDocument, PatternSet, RoleAnnotationDocument, SCHEMA_EQUATION, SCHEMA_MODEL_GRAPH,
    SCHEMA_PATTERN_SET, SCHEMA_ROLE_ANNOTATION, SCHEMA_CANONICAL_REQUEST, SCHEMA_CANONICAL_RESULT,
};

/// 可导出的本 crate 契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "model_graph",
    "pattern_set",
    "role_annotation",
    "equation",
    "canonical_request",
    "canonical_result",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("model_graph", SCHEMA_MODEL_GRAPH),
    ("pattern_set", SCHEMA_PATTERN_SET),
    ("role_annotation", SCHEMA_ROLE_ANNOTATION),
    ("equation", SCHEMA_EQUATION),
    ("canonical_request", SCHEMA_CANONICAL_REQUEST),
    ("canonical_result", SCHEMA_CANONICAL_RESULT),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`（不猜、不返回上一个）。
///
/// `PatternRequest`（图 + 模式集的 Rust 聚合）没有独立的 schema id：它只是两个端口的聚合；
/// canonical 请求和结果则是单独的领域契约，因此在此登记。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "model_graph" => schema_for!(ModelGraph),
        "pattern_set" => schema_for!(PatternSet),
        "role_annotation" => schema_for!(RoleAnnotationDocument),
        "equation" => schema_for!(EquationDocument),
        "canonical_request" => schema_for!(GraphPairRequest),
        "canonical_result" => schema_for!(CompareResult),
        _ => return None,
    };
    serde_json::to_value(schema).ok()
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}
