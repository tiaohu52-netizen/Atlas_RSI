//! Shared-plan contract laws: structural plan law and result completeness.

use crate::report::{violation, Violation};
use atlas_assembly_contract::{
    subsumption_gates, subsumption_violations, SharedNode, SharedPlan, SharedPlanResult,
    SCHEMA_SHARED_PLAN, SCHEMA_SHARED_PLAN_RESULT,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const ID_SHARED_PLAN_STRUCTURE: &str = "shared_plan.structure";
pub(crate) const TH_SHARED_PLAN_STRUCTURE: &str =
    "共享计划结构违规数必须 ≤ 0（schema、root、节点/边引用、effect、可达性）";
pub(crate) const FIX_SHARED_PLAN_STRUCTURE: &str =
    "用 capability plan / component plan 生成共享计划；补齐 globals/cell 引用，不要留孤儿节点或 action 节点";

pub(crate) const ID_SHARED_PLAN_RESULT_COMPLETE: &str = "shared_plan_result.complete";
pub(crate) const TH_SHARED_PLAN_RESULT_COMPLETE: &str =
    "运行结果完备性与 root 状态不一致项数必须 ≤ 0（complete ↔ 全部 root ready/cached、root 有 step、root_schemas 匹配）";
pub(crate) const FIX_SHARED_PLAN_RESULT_COMPLETE: &str =
    "重新运行 component/capability plan；不要手改 complete/status/output/root_schemas";

pub(crate) fn check_shared_plan(value: &Value) -> Vec<Violation> {
    let plan: SharedPlan = match serde_json::from_value(value.clone()) {
        Ok(plan) => plan,
        Err(error) => {
            return vec![violation(
                ID_SHARED_PLAN_STRUCTURE,
                TH_SHARED_PLAN_STRUCTURE,
                FIX_SHARED_PLAN_STRUCTURE,
                &format!("无法按 atlas.shared_plan/1 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    if plan.schema != SCHEMA_SHARED_PLAN {
        messages.push(format!("schema 必须是 {SCHEMA_SHARED_PLAN}，得到 {}", plan.schema));
    }
    if plan.roots.is_empty() {
        messages.push("roots 不能为空".into());
    }
    let mut root_seen = BTreeSet::new();
    for root in &plan.roots {
        if !root_seen.insert(root.as_str()) {
            messages.push(format!("root `{root}` 重复"));
        }
    }
    let mut nodes: BTreeMap<&str, &SharedNode> = BTreeMap::new();
    for node in &plan.nodes {
        if node.id.trim().is_empty() {
            messages.push("node id 不能为空".into());
        } else if nodes.contains_key(node.id.as_str()) {
            messages.push(format!("node id `{}` 重复", node.id));
        }
        if node.operation.trim().is_empty() || node.output_schema.trim().is_empty() {
            messages.push(format!("node `{}` 的 operation/output_schema 不能为空", node.id));
        }
        if node.effect != "read" {
            messages.push(format!("node `{}` 的 effect `{}` 不是 read", node.id, node.effect));
        }
        nodes.entry(node.id.as_str()).or_insert(node);
    }
    for node in &plan.nodes {
        for (role, source) in &node.inputs {
            if role.trim().is_empty() {
                messages.push(format!("node `{}` 有空输入 role", node.id));
            }
            if let Some(name) = source.strip_prefix("global:") {
                if !plan.globals.contains_key(name) {
                    messages.push(format!(
                        "node `{}` 输入 `{role}` 引用未声明 global `{name}`",
                        node.id
                    ));
                }
            } else if let Some(dep) = source.strip_prefix("cell:") {
                if !nodes.contains_key(dep) {
                    messages.push(format!(
                        "node `{}` 输入 `{role}` 引用未知 cell `{dep}`",
                        node.id
                    ));
                }
            } else {
                messages.push(format!(
                    "node `{}` 输入 `{role}` 源 `{source}` 必须以 global:/cell: 开头",
                    node.id
                ));
            }
        }
    }
    for root in &plan.roots {
        if !nodes.contains_key(root.as_str()) {
            messages.push(format!("root `{root}` 不是已声明 node"));
        }
    }
    let mut visited = BTreeSet::new();
    let mut temp = BTreeSet::new();
    for root in &plan.roots {
        visit(root, &nodes, &mut visited, &mut temp, &mut messages);
    }
    for node in &plan.nodes {
        if !visited.contains(node.id.as_str()) {
            messages.push(format!("node `{}` 从 roots 不可达", node.id));
        }
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_SHARED_PLAN_STRUCTURE,
                TH_SHARED_PLAN_STRUCTURE,
                FIX_SHARED_PLAN_STRUCTURE,
                &message,
            )
        })
        .collect()
}

fn visit(
    id: &str,
    nodes: &BTreeMap<&str, &SharedNode>,
    visited: &mut BTreeSet<String>,
    temp: &mut BTreeSet<String>,
    messages: &mut Vec<String>,
) {
    if visited.contains(id) {
        return;
    }
    if !temp.insert(id.to_string()) {
        messages.push(format!("cell 依赖成环：`{id}`"));
        return;
    }
    if let Some(node) = nodes.get(id) {
        for source in node.inputs.values() {
            if let Some(dep) = source.strip_prefix("cell:") {
                visit(dep, nodes, visited, temp, messages);
            }
        }
    }
    temp.remove(id);
    visited.insert(id.to_string());
}

pub(crate) fn check_shared_plan_result(value: &Value) -> Vec<Violation> {
    let result: SharedPlanResult = match serde_json::from_value(value.clone()) {
        Ok(result) => result,
        Err(error) => {
            return vec![violation(
                ID_SHARED_PLAN_RESULT_COMPLETE,
                TH_SHARED_PLAN_RESULT_COMPLETE,
                FIX_SHARED_PLAN_RESULT_COMPLETE,
                &format!("无法按 atlas.shared_plan_result/1 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    if result.schema != SCHEMA_SHARED_PLAN_RESULT {
        messages.push(format!(
            "schema 必须是 {SCHEMA_SHARED_PLAN_RESULT}，得到 {}",
            result.schema
        ));
    }
    if result.roots.is_empty() {
        messages.push("roots 不能为空".into());
    }
    let mut root_seen = BTreeSet::new();
    let mut all_ready = true;
    for root in &result.roots {
        if !root_seen.insert(root.as_str()) {
            messages.push(format!("root `{root}` 重复"));
        }
        let Some(step) = result.steps.get(root) else {
            messages.push(format!("root `{root}` 没有 step"));
            all_ready = false;
            continue;
        };
        if step.status.trim().is_empty() {
            messages.push(format!("root `{root}` 的 status 为空"));
        }
        let ready = matches!(step.status.as_str(), "ready" | "cached");
        if !ready {
            all_ready = false;
        }
        if ready && step.output.is_none() {
            messages.push(format!("root `{root}` 是 {} 但没有 output", step.status));
        }
        if let (Some(expected), Some(output)) =
            (result.root_schemas.get(root), step.output.as_ref())
        {
            if &output.schema != expected {
                messages.push(format!(
                    "root `{root}` 的 output schema `{}` 与 root_schemas `{expected}` 不一致",
                    output.schema
                ));
            }
        }
    }
    if result.complete != all_ready {
        messages.push(format!(
            "complete={} 与 roots 实际状态（all_ready={all_ready}）不一致",
            result.complete
        ));
    }
    for root in result.root_schemas.keys() {
        if !result.roots.contains(root) {
            messages.push(format!("root_schemas 含未知 root `{root}`"));
        }
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_SHARED_PLAN_RESULT_COMPLETE,
                TH_SHARED_PLAN_RESULT_COMPLETE,
                FIX_SHARED_PLAN_RESULT_COMPLETE,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_CACHE_SUBSUMPTION_SOUND: &str = "cache.subsumption_sound";
pub(crate) const TH_CACHE_SUBSUMPTION_SOUND: &str =
    "derived 缓存命中的违例数必须 ≤ 0（显式派生计划合法、四闸可复算且全过、L2 节点全覆盖、来源键可定位）";
pub(crate) const FIX_CACHE_SUBSUMPTION_SOUND: &str =
    "为 hit_kind=derived 附带合法 atlas.shared_plan/1 派生计划与四闸判定；任一闸失败时不要标记 derived";

/// Verify every `hit_kind = derived` result step.
///
/// The rule can only verify contract facts: plan legality, the four semantic
/// gates, and the declared L2 node set. Catalog admission of L2 operations is
/// enforced by the runner, which owns the catalog; this rule rejects any record
/// whose declaration is internally inconsistent or unsound.
pub(crate) fn check_cache_subsumption(value: &Value) -> Vec<Violation> {
    let result: SharedPlanResult = match serde_json::from_value(value.clone()) {
        Ok(result) => result,
        Err(error) => {
            return vec![violation(
                ID_CACHE_SUBSUMPTION_SOUND,
                TH_CACHE_SUBSUMPTION_SOUND,
                FIX_CACHE_SUBSUMPTION_SOUND,
                &format!("无法按 atlas.shared_plan_result/1 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    for (step_id, step) in &result.steps {
        if step.hit_kind.as_deref() != Some("derived") {
            continue;
        }
        let Some(record) = &step.derivation else {
            messages.push(format!("step `{step_id}` 标记 derived 但没有 derivation 记录"));
            continue;
        };
        if record.source_key.trim().is_empty() {
            messages.push(format!("step `{step_id}` 的 derivation.source_key 为空"));
        }
        let gates = subsumption_gates(
            &record.source_semantic,
            &record.request_semantic,
            &record.conditioned,
            &record.normalization,
        );
        if record.gates != gates {
            messages.push(format!(
                "step `{step_id}` 的 gates 声明与可复算结果不一致"
            ));
        }
        for reason in subsumption_violations(
            &record.source_semantic,
            &record.request_semantic,
            &record.conditioned,
            &record.normalization,
        ) {
            messages.push(format!("step `{step_id}` 派生不成立：{reason}"));
        }
        let plan_value = match serde_json::to_value(&record.plan) {
            Ok(value) => value,
            Err(error) => {
                messages.push(format!("step `{step_id}` 的派生计划无法序列化：{error}"));
                continue;
            }
        };
        for plan_violation in check_shared_plan(&plan_value) {
            messages.push(format!(
                "step `{step_id}` 的派生计划结构违规：{}",
                plan_violation.at
            ));
        }
        let node_ids: BTreeSet<&str> = record
            .plan
            .nodes
            .iter()
            .map(|node| node.id.as_str())
            .collect();
        let l2_ids: BTreeSet<&str> = record.l2_nodes.iter().map(String::as_str).collect();
        if node_ids != l2_ids {
            messages.push(format!(
                "step `{step_id}` 的 l2_nodes 未覆盖派生计划全部节点"
            ));
        }
        if !record.plan.globals.contains_key(&record.source_global) {
            messages.push(format!(
                "step `{step_id}` 的 source_global `{}` 未在派生计划中声明",
                record.source_global
            ));
        }
        for normalization in &record.normalization {
            if !node_ids.contains(normalization.as_str()) {
                messages.push(format!(
                    "step `{step_id}` 的归一化节点 `{normalization}` 不在派生计划中"
                ));
            }
        }
        if let Some(output) = &step.output {
            for root in &record.plan.roots {
                if let Some(root_node) = record.plan.nodes.iter().find(|node| &node.id == root) {
                    if root_node.output_schema != output.schema {
                        messages.push(format!(
                            "step `{step_id}` 的派生 root `{root}` 产出 {}，步骤输出为 {}",
                            root_node.output_schema, output.schema
                        ));
                    }
                }
            }
        }
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_CACHE_SUBSUMPTION_SOUND,
                TH_CACHE_SUBSUMPTION_SOUND,
                FIX_CACHE_SUBSUMPTION_SOUND,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
