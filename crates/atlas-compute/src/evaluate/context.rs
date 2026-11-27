//! Track declared observation contexts without inventing missing source facts.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use crate::contract::Computation;

/// Collect leaf sources through the original graph. A constant has no
/// observation context; every other unresolved leaf is retained as unknown.
fn collect(
    node_id: &str,
    computation: &Computation,
    seen: &mut BTreeSet<String>,
    sources: &mut BTreeMap<String, Option<Map<String, Value>>>,
    formulas: &atlas_formula::Library,
) {
    if !seen.insert(node_id.to_string()) { return; }
    let Some(node) = computation.nodes.iter().find(|n| n.id == node_id) else { return; };
    if node.args.is_empty() && !crate::op_meta::is_literal_source(&node.op, formulas) {
        sources.insert(format!("node:{node_id}"), None);
    }
    for arg in &node.args {
        if let Some(id) = &arg.input {
            let context = computation.inputs.iter().find(|i| &i.id == id)
                .and_then(|i| i.meta.get("measurement_context"))
                .and_then(Value::as_object).cloned();
            sources.insert(format!("input:{id}"), context);
        } else if let Some(id) = &arg.node {
            collect(id, computation, seen, sources, formulas);
        } else if let Some(id) = &arg.object {
            sources.insert(format!("object:{id}"), None);
        }
    }
}

/// Method identity records the executed expression and bindings. It is a
/// declaration of the graph, not independent evidence that a backend ran it.
fn method(computation: &Computation, node_id: &str) -> Value {
    let Some(node) = computation.nodes.iter().find(|n| n.id == node_id) else { return Value::Null; };
    let arguments: Vec<Value> = node.args.iter().map(|arg| {
        let source = if let Some(input) = &arg.input { json!({"input": input}) }
            else if let Some(upstream) = &arg.node {
                json!({"node": method(computation, upstream), "output": arg.output})
            } else if let Some(object) = &arg.object { json!({"object": object}) }
            else { Value::Null };
        json!({"port": arg.port, "source": source, "meta": arg.meta})
    }).collect();
    // 回放记录必须带上本次真正用到的公式源，否则「本地公式算出来的数」不可复算。
    // 来源与 `formula_library()` 保持一致：正式字段优先，旧 meta 只在正式字段为空时兼容。
    let formula_sources = if computation.local_formulas.is_empty() {
        computation.meta.get("formula_sources").cloned().unwrap_or(json!([]))
    } else {
        json!(computation.local_formulas)
    };
    json!({"op": node.op, "params": node.params, "meta": node.meta,
           "arguments": arguments,
           "formula_sources": formula_sources})
}

/// Metadata derived from input declarations. Values are claims, not verified
/// evidence. Missing or conflicting values remain null, with all sources kept.
pub(super) fn metadata(
    computation: &Computation,
    node: &str,
    formulas: &atlas_formula::Library,
) -> Map<String, Value> {
    let mut sources = BTreeMap::new();
    collect(node, computation, &mut BTreeSet::new(), &mut sources, formulas);
    if !sources.values().any(Option::is_some) {
        return definition_stamp(computation, node);
    }
    let keys: BTreeSet<String> = sources.values().flatten()
        .flat_map(|m| m.keys().cloned()).collect();
    let mut context = Map::new();
    if keys.is_empty() { context.insert("source_context".into(), Value::Null); }
    for key in keys {
        let mut iter = sources.values();
        let first = iter.next().and_then(|ctx| ctx.as_ref()).and_then(|ctx| ctx.get(&key));
        let common = first.filter(|v| !v.is_null()).filter(|value| {
            iter.all(|ctx| ctx.as_ref().and_then(|ctx| ctx.get(&key)) == Some(*value))
        });
        context.insert(key, common.cloned().unwrap_or(Value::Null));
    }
    context.insert("derivation_method".into(), method(computation, node));
    let mut meta = definition_stamp(computation, node);
    meta.insert("measurement_context".into(), Value::Object(context));
    let provenance: BTreeMap<String, Value> = sources.keys().map(|key| {
        let record = key.strip_prefix("input:").and_then(|id| {
            computation.inputs.iter().find(|input| input.id == id)
                .and_then(|input| input.meta.get("bundle_source"))
        }).cloned().unwrap_or(Value::Null);
        (key.clone(), record)
    }).collect();
    meta.insert("measurement_context_lineage".into(), json!({
        "basis": "input_declarations", "sources": sources, "source_provenance": provenance,
    }));
    meta
}

/// 结果盖上「用的是哪一份数学」：节点 `op` 解析到分发公式库里的定义时，把它的内容摘要
/// 写进输出 `meta`（键名是契约词汇 `estimator_digest`，见 `atlas_core::definition`）。
///
/// 为什么要这一枚章：设计 §2.3 把估计器的身份定义为**定义的内容摘要**，名字只作展示；
/// 而比较链路（`estimator_admission`）看的是 `caliber.extra.estimator_digest`。生产者不写
/// 摘要，「estimator 不混」就退化成字符串相等 —— 同名不同义照样比、同义不同名照样拒。
/// `op` 解析不到定义（外部后端报的称呼、文档里自造的估计器）时**不写**：那是
/// `name_only`，比较结论最多 `undetermined`，不编一个摘要冒充身份。
fn definition_stamp(computation: &Computation, node: &str) -> Map<String, Value> {
    let mut meta = Map::new();
    let Some(op) = computation
        .nodes
        .iter()
        .find(|item| item.id == node)
        .map(|item| item.op.as_str())
    else {
        return meta;
    };
    if let Some(digest) = atlas_formula::normalize::definition_digest(op) {
        meta.insert(
            atlas_core::ESTIMATOR_DIGEST_KEY.to_string(),
            Value::String(digest.to_string()),
        );
    }
    meta
}

/// Preserve output claims separately; a claim cannot replace an unknown or
/// conflicting upstream field. When no source context exists, preserve legacy
/// output metadata without calling it derived evidence.
pub(super) fn output_metadata(
    mut declared: Map<String, Value>, mut derived: Map<String, Value>,
) -> Map<String, Value> {
    if derived.is_empty() { return declared; }
    let claim = declared.remove("measurement_context");
    if let Some(claim) = claim {
        if let (Some(actual), Some(claimed)) = (
            derived.get_mut("measurement_context").and_then(Value::as_object_mut),
            claim.as_object(),
        ) {
            for (key, value) in claimed {
                if actual.get(key) != Some(value) { actual.insert(key.clone(), Value::Null); }
            }
        } else if let Some(actual) = derived.get_mut("measurement_context").and_then(Value::as_object_mut) {
            actual.insert("invalid_output_claim".into(), Value::Null);
        }
        derived.insert("measurement_context_claim".into(), claim);
    }
    // Reserved provenance fields are computed here and cannot be overwritten.
    for (key, value) in derived { declared.insert(key, value); }
    declared
}
