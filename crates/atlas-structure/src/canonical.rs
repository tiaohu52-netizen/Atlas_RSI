//! 名称无关的确定性图规范序列化与比较。
use std::collections::BTreeMap;

use atlas_digest::sha256_hex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::graph::ModelGraph;

/// Compare 请求 schema kind。
pub const KIND_CANONICAL_REQUEST: &str = "canonical_request";
/// Compare 结果 schema kind。
pub const KIND_CANONICAL_RESULT: &str = "canonical_result";

/// 两图比较请求；过滤规则由调用方按 JSON Pointer 显式给出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GraphPairRequest {
    /// 固定为 [`crate::SCHEMA_CANONICAL_REQUEST`]。
    pub schema: String,
    /// 左图；允许缺失以返回 unresolved，而不是伪装成不同。
    #[serde(default)]
    pub left: Option<ModelGraph>,
    /// 右图；允许缺失以返回 unresolved，而不是伪装成不同。
    #[serde(default)]
    pub right: Option<ModelGraph>,
    /// JSON Pointer 路径列表，仅精确命中的字段会被移除；空表表示不额外过滤。
    #[serde(default)]
    pub filtered_fields: Vec<String>,
    /// 拓扑候选访问预算；0 表示不允许访问候选。
    #[serde(default = "default_budget")]
    pub budget: usize,
}

fn default_budget() -> usize { 100_000 }

/// 比较状态，canonical 相同是该算法的强结论；不同不等同于任意图同构判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompareStatus {
    /// 找到相同的名称无关规范序列。
    IdenticalCanonical,
    /// 发现图节点/边上的确定结构差异。
    Different,
    /// 非规范特征无法区分，或输入/预算不足。
    Unresolved,
}

/// 单图 canonical 序列化的失败类别。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalError {
    /// 某个输入引用不存在的节点。
    MissingInput {
        /// 输入列表里引用了不存在节点的那个节点。
        node: String,
        /// 被引用但图中不存在的节点 id。
        input: String,
    },
    /// 图包含环。
    Cycle,
    /// 拓扑候选枚举预算耗尽。
    BudgetExhausted,
    /// 比较请求中的图缺失。
    MissingGraph,
    /// 节点 id 重复或为空。
    InvalidNodeId,
    /// 摘要不同，但当前通用证据不足以证明两图非同构。
    ComparisonIncomplete,
}

/// 单图规范化产物。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CanonicalResult {
    /// 固定为 [`crate::SCHEMA_CANONICAL_RESULT`]。
    pub schema: String,
    /// 规范 JSON 字节的 UTF-8 文本。
    pub canonical: String,
    /// SHA-256，小写十六进制；仅为规范序列摘要，不是同构证明。
    pub sha256: String,
}

/// 两图比较产物。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CompareResult {
    /// 固定为 [`crate::SCHEMA_CANONICAL_RESULT`]。
    pub schema: String,
    /// 比较状态。
    pub status: CompareStatus,
    /// 两侧摘要；不可规范化的一侧为 None。
    pub left_sha256: Option<String>,
    /// 两侧摘要；不可规范化的一侧为 None。
    pub right_sha256: Option<String>,
    /// unresolved 的机器可读原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unresolved: Option<CanonicalError>,
}

/// 对图生成名称无关的确定性规范 JSON 与 SHA-256。
pub fn canonicalize(graph: &ModelGraph, filtered_fields: &[String], budget: usize) -> Result<CanonicalResult, CanonicalError> {
    let canonical = canonical_value(graph, filtered_fields, budget)?;
    let text = serde_json::to_string(&canonical).expect("JSON Value serialization is infallible");
    Ok(CanonicalResult { schema: crate::SCHEMA_CANONICAL_RESULT.to_string(), sha256: sha256_hex(text.as_bytes()), canonical: text })
}

/// 对两图执行规范比较。任一图缺失、非法或搜索耗尽时显式返回 unresolved。
pub fn compare(request: &GraphPairRequest) -> CompareResult {
    let unresolved = |error| CompareResult { schema: crate::SCHEMA_CANONICAL_RESULT.to_string(), status: CompareStatus::Unresolved, left_sha256: None, right_sha256: None, unresolved: Some(error) };
    let (Some(left), Some(right)) = (&request.left, &request.right) else {
        return unresolved(CanonicalError::MissingGraph);
    };
    let left = match canonicalize(left, &request.filtered_fields, request.budget) { Ok(v) => v, Err(e) => return unresolved(e) };
    let right = match canonicalize(right, &request.filtered_fields, request.budget) { Ok(v) => v, Err(e) => return unresolved(e) };
    let status = if left.canonical == right.canonical {
        CompareStatus::IdenticalCanonical
    } else if has_structural_difference(left.canonical.as_str(), right.canonical.as_str()) {
        CompareStatus::Different
    } else {
        return unresolved(CanonicalError::ComparisonIncomplete);
    };
    CompareResult { schema: crate::SCHEMA_CANONICAL_RESULT.to_string(), status, left_sha256: Some(left.sha256), right_sha256: Some(right.sha256), unresolved: None }
}

fn has_structural_difference(left: &str, right: &str) -> bool {
    let (Ok(left), Ok(right)) = (serde_json::from_str::<Value>(left), serde_json::from_str::<Value>(right)) else { return false; };
    let (Some(left_nodes), Some(right_nodes)) = (left.get("nodes").and_then(Value::as_array), right.get("nodes").and_then(Value::as_array)) else { return false; };
    if left_nodes.len() != right_nodes.len() { return true; }
    let mut left_kinds: Vec<String> = left_nodes.iter().filter_map(|n| n.get("kind").and_then(Value::as_str).map(str::to_owned)).collect();
    let mut right_kinds: Vec<String> = right_nodes.iter().filter_map(|n| n.get("kind").and_then(Value::as_str).map(str::to_owned)).collect();
    left_kinds.sort();
    right_kinds.sort();
    if left_kinds != right_kinds { return true; }
    let left_edges: usize = left_nodes.iter().map(|n| n.get("inputs").and_then(Value::as_array).map_or(0, Vec::len)).sum();
    let right_edges: usize = right_nodes.iter().map(|n| n.get("inputs").and_then(Value::as_array).map_or(0, Vec::len)).sum();
    left_edges != right_edges
}

fn canonical_value(graph: &ModelGraph, filters: &[String], budget: usize) -> Result<Value, CanonicalError> {
    let mut ids = BTreeMap::new();
    for (i, node) in graph.nodes.iter().enumerate() {
        if node.id.trim().is_empty() || ids.insert(node.id.as_str(), i).is_some() {
            return Err(CanonicalError::InvalidNodeId);
        }
    }
    let mut input_indices = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        let mut inputs = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            inputs.push(*ids.get(input.as_str()).ok_or_else(|| CanonicalError::MissingInput { node: node.id.clone(), input: input.clone() })?);
        }
        input_indices.push(inputs);
    }
    let mut indegree: Vec<usize> = input_indices.iter().map(Vec::len).collect();
    let mut consumers = vec![Vec::new(); graph.nodes.len()];
    for (target, inputs) in input_indices.iter().enumerate() { for source in inputs { consumers[*source].push(target); } }
    let mut best: Option<String> = None;
    let mut count = 0usize;
    let mut order = Vec::with_capacity(graph.nodes.len());
    let mut used = vec![false; graph.nodes.len()];
    search_orders(graph, filters, &input_indices, &consumers, &mut indegree, &mut used, &mut order, &mut count, budget, &mut best)?;
    best.map(|canonical| serde_json::from_str(&canonical).map_err(|_| CanonicalError::Cycle)).unwrap_or(Err(CanonicalError::Cycle))
}

#[allow(clippy::too_many_arguments)]
fn search_orders(graph: &ModelGraph, filters: &[String], inputs: &[Vec<usize>], consumers: &[Vec<usize>], indegree: &mut [usize], used: &mut [bool], order: &mut Vec<usize>, count: &mut usize, budget: usize, best: &mut Option<String>) -> Result<(), CanonicalError> {
    if order.len() == graph.nodes.len() {
        *count += 1;
        if *count > budget { return Err(CanonicalError::BudgetExhausted); }
        let candidate = serialize_order(graph, filters, inputs, order);
        if best.as_ref().map_or(true, |current| candidate < *current) { *best = Some(candidate); }
        return Ok(());
    }
    let ready: Vec<usize> = (0..used.len()).filter(|i| !used[*i] && indegree[*i] == 0).collect();
    if ready.is_empty() { return Err(CanonicalError::Cycle); }
    for i in ready {
        *count += 1;
        if *count > budget { return Err(CanonicalError::BudgetExhausted); }
        used[i] = true; order.push(i);
        for &next in &consumers[i] { indegree[next] -= 1; }
        search_orders(graph, filters, inputs, consumers, indegree, used, order, count, budget, best)?;
        for &next in &consumers[i] { indegree[next] += 1; }
        order.pop(); used[i] = false;
    }
    Ok(())
}

fn serialize_order(graph: &ModelGraph, filters: &[String], inputs: &[Vec<usize>], order: &[usize]) -> String {
    let mut canonical_index = vec![0usize; order.len()];
    for (position, original) in order.iter().enumerate() { canonical_index[*original] = position; }
    let nodes: Vec<Value> = order.iter().enumerate().map(|(position, original)| {
        let node = &graph.nodes[*original];
        let mut value = json!({ "kind": node.kind.as_str(), "inputs": inputs[*original].iter().enumerate().map(|(position, i)| json!({ "position": position, "source": canonical_index[*i] })).collect::<Vec<_>>(), "attrs": node.attrs, "shape": node.shape, "unit": node.unit });
        let node_prefix = format!("/nodes/{position}/");
        let node_filters: Vec<String> = filters.iter().filter_map(|pointer| {
            pointer.strip_prefix("/nodes/*/").or_else(|| pointer.strip_prefix(node_prefix.as_str())).map(|tail| format!("/{tail}"))
        }).collect();
        remove_filtered(&mut value, &node_filters);
        value
    }).collect();
    // Provenance identity (model digest, tensor names, origins) is not graph structure.
    // Keep declared axes and explicit missing facts; consumers can compare tensor inventories separately.
    let mut root = json!({ "schema": graph.schema, "axes": graph.axes, "nodes": nodes, "missing": graph.missing, "extensions": graph.extensions });
    remove_filtered(&mut root, filters);
    serde_json::to_string(&root).expect("JSON Value serialization is infallible")
}

fn remove_filtered(value: &mut Value, filters: &[String]) {
    for pointer in filters {
        if pointer.is_empty() {
            *value = Value::Null;
            continue;
        }
        let segments: Vec<String> = pointer
            .split('/')
            .skip(1)
            .map(|s| s.replace("~1", "/").replace("~0", "~"))
            .collect();
        if !segments.is_empty() {
            remove_at(value, &segments);
        }
    }
}

fn remove_at(value: &mut Value, segments: &[String]) -> bool {
    let Some((head, tail)) = segments.split_first() else { return false; };
    if tail.is_empty() {
        return match value {
            Value::Object(map) => map.remove(head).is_some(),
            Value::Array(array) => match head.parse::<usize>() {
                Ok(index) if index < array.len() => { array.remove(index); true }
                _ => false,
            },
            _ => false,
        };
    }
    match value {
        Value::Object(map) => map.get_mut(head).is_some_and(|child| remove_at(child, tail)),
        Value::Array(array) => match head.parse::<usize>() {
            Ok(index) => array.get_mut(index).is_some_and(|child| remove_at(child, tail)),
            Err(_) => false,
        },
        _ => false,
    }
}
