//! 测试公共构件：只用**线格式**建图（`serde_json` → `ModelGraph`），
//! 这样每个测试同时钉住「契约能吃下这个 JSON」和「判定结果」。
//!
//! 测试数据里没有任何架构词汇：节点 id 一律 `n0..`，属性键一律通用数据流名。
//! 这正是本 crate 的存在理由——识别路径不读名字。

#![allow(dead_code)]

use atlas_structure::{graph::ModelGraph, MissingStructure, NodeKind, PatternRequest, SCHEMA_MODEL_GRAPH};
use serde_json::{json, Value};

/// 由 JSON 线格式得到一张图。
pub fn graph(nodes: &Value) -> ModelGraph {
    let document = json!({
        "schema": SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:fixture",
        "nodes": nodes,
    });
    let parsed: ModelGraph = serde_json::from_value(document).expect("夹具必须是合法的 atlas.model_graph/1");
    parsed
}

/// 一个数据流节点。
pub fn node(id: &str, kind: &str, inputs: &[&str]) -> Value {
    json!({
        "id": id,
        "kind": kind,
        "inputs": inputs.iter().map(|item| item.to_string()).collect::<Vec<_>>(),
        "attrs": {},
        "shape": [],
    })
}

/// 带形状与属性的节点（形状是归一化类模式的判据）。
pub fn shaped(id: &str, kind: &str, inputs: &[&str], shape: Value, attrs: Value) -> Value {
    json!({
        "id": id,
        "kind": kind,
        "inputs": inputs.iter().map(|item| item.to_string()).collect::<Vec<_>>(),
        "attrs": attrs,
        "shape": shape,
    })
}

/// 一次匹配请求：图 + 调用方自带的模式（含随数据分发的 id）。
pub fn request(nodes: &Value, shipped: &[&str]) -> PatternRequest {
    serde_json::from_value(json!({
        "graph": {
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "sha256:fixture",
            "nodes": nodes,
        },
        "shipped": shipped.iter().map(|id| id.to_string()).collect::<Vec<_>>(),
    }))
    .expect("请求夹具必须合法")
}

/// 原语名（测试里写字符串，避免把枚举构造铺满每个夹具）。
pub fn kind(name: &str) -> NodeKind {
    NodeKind::parse(name)
}

/// 文档里某个对象的标注。
pub fn annotation_of<'a>(
    document: &'a atlas_structure::RoleAnnotationDocument,
    object_id: &str,
) -> &'a atlas_structure::RoleAnnotation {
    document
        .annotations
        .iter()
        .find(|item| item.object_id == object_id)
        .unwrap_or_else(|| panic!("标注里没有对象 {object_id}"))
}

/// 命中某模式的所有对象地址。
pub fn role_objects(
    document: &atlas_structure::RoleAnnotationDocument,
    role: &str,
) -> Vec<String> {
    let mut ids: Vec<String> = document
        .annotations
        .iter()
        .filter(|item| item.role == role)
        .map(|item| item.object_id.clone())
        .collect();
    ids.sort();
    ids
}

/// 文档里全部 `missing` 文本（拼接后做包含性断言）。
pub fn missing_text(document: &atlas_structure::RoleAnnotationDocument) -> String {
    let mut entries: Vec<&MissingStructure> = document.missing.iter().collect();
    for annotation in &document.annotations {
        entries.extend(annotation.missing.iter());
    }
    entries
        .iter()
        .map(|entry| format!("{} | {} | {}", entry.what, entry.expected, entry.found))
        .collect::<Vec<_>>()
        .join("\n")
}

/// 不变量：图里每个节点都至少出现在一条标注的成员里（**匹配不上也照样可寻址**）。
pub fn assert_every_node_is_addressable(
    graph: &ModelGraph,
    document: &atlas_structure::RoleAnnotationDocument,
) {
    for node in &graph.nodes {
        assert!(
            document
                .annotations
                .iter()
                .any(|item| item.members.contains(&node.id)),
            "节点 {} 在标注文档里无处寻址",
            node.id
        );
    }
}
