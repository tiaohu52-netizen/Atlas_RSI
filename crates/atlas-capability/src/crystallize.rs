//! Propose a reusable composition for a path found in multiple execution records.
//!
//! The proposal includes the path, its occurrence count, the conditions in the
//! source records, and a composition definition. The user can check and load the
//! definition through the public component catalog.

use atlas_assembly_contract::{
    CompositionDefinition, CompositionStep, InputValue, Port, SharedNode, SharedPlan,
    SharedPlanResult, TypedOutput, SCHEMA_COMPONENT_DEFINITION, SCHEMA_SHARED_PLAN,
    SCHEMA_SHARED_PLAN_RESULT,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

use crate::artifacts::ArtifactRef;

/// Crystal request contract id.
pub const SCHEMA_CRYSTALLIZE_REQUEST: &str = "atlas.plan_crystal_request/1";

/// Execution receipt contract id; the receipt of one shared-plan run.
///
/// `atlas.plan.receipt/1` already belongs to the flow family, so the shared-plan
/// receipt is registered under its own id instead of reusing a second contract for the
/// same name.
pub const SCHEMA_PLAN_RECEIPT: &str = "atlas.shared_plan_receipt/1";

/// Crystal result contract id.
pub const SCHEMA_PLAN_CRYSTAL: &str = "atlas.plan_crystal/1";

/// One execution receipt: the plan, its result, and the observed conditions.
///
/// A receipt is the only honest support for a crystal: it names the plan that was
/// actually executed, the result that was actually produced, and the conditions it
/// was produced under. `atlas capability run --receipt` writes it; nothing here
/// invents a run that did not happen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanReceipt {
    /// Schema id; must equal [`SCHEMA_PLAN_RECEIPT`].
    pub schema: String,
    /// Executed shared plan.
    pub plan: SharedPlan,
    /// Result of that execution.
    pub result: SharedPlanResult,
    /// Conditions observed for this execution (split/skeleton/alpha/seed/...).
    #[serde(default)]
    pub conditions: BTreeMap<String, String>,
    /// Execution identity (session + monotonic seq or a caller-declared nonce; old
    /// `/1` receipts may omit it).
    ///
    /// 字节相同的两次**独立**执行此前无法区分（重试与恢复重读会把同一份回执数两次）；
    /// 带上执行身份后，`crystallize` 按它去重——同一执行只计一次，两次独立执行各计一次。
    /// `atlas capability run --receipt` 的生产端在写回执时填它。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    /// 本回执消费的外部工件引用（内容寻址、带证据层级）。
    ///
    /// 老回执省略即视为空；生产方只登记这次执行真正读过的上游产物。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upstream: Vec<ArtifactRef>,
}

/// Structural law of one receipt: plan, result and conditions must describe the
/// same execution. Names are open vocabulary; only emptiness is refused.
pub fn receipt_violations(receipt: &PlanReceipt) -> Vec<String> {
    let mut violations = Vec::new();
    if receipt.schema != SCHEMA_PLAN_RECEIPT {
        violations.push(format!(
            "receipt schema 必须是 {SCHEMA_PLAN_RECEIPT}，得到 {}",
            receipt.schema
        ));
    }
    if receipt.plan.schema != SCHEMA_SHARED_PLAN {
        violations.push(format!(
            "receipt 的 plan schema 必须是 {SCHEMA_SHARED_PLAN}，得到 {}",
            receipt.plan.schema
        ));
    }
    if receipt.result.schema != SCHEMA_SHARED_PLAN_RESULT {
        violations.push(format!(
            "receipt 的 result schema 必须是 {SCHEMA_SHARED_PLAN_RESULT}，得到 {}",
            receipt.result.schema
        ));
    }
    if receipt.plan.id.trim().is_empty() {
        violations.push("receipt 的 plan.id 为空".to_string());
    } else if receipt.result.id != receipt.plan.id {
        violations.push(format!(
            "receipt 的 result.id `{}` 与 plan.id `{}` 不是同一次执行",
            receipt.result.id, receipt.plan.id
        ));
    }
    if receipt.plan.roots.is_empty() {
        violations.push("receipt 的计划没有 roots".to_string());
    }
    if !receipt.result.roots.is_empty() {
        let declared: BTreeSet<&str> = receipt.plan.roots.iter().map(String::as_str).collect();
        for root in &receipt.result.roots {
            if !declared.contains(root.as_str()) {
                violations.push(format!(
                    "receipt 的 result root `{root}` 不是计划声明的 root"
                ));
            }
        }
    }
    for node in &receipt.plan.nodes {
        if !receipt.result.steps.contains_key(&node.id) {
            violations.push(format!(
                "receipt 的结果没有记录节点 `{}` 的执行状态",
                node.id
            ));
        }
    }
    for step_id in receipt.result.steps.keys() {
        if !receipt
            .plan
            .nodes
            .iter()
            .any(|node| node.id == *step_id)
        {
            violations.push(format!(
                "receipt 的结果含计划里没有的 cell `{step_id}`"
            ));
        }
    }
    for (key, value) in &receipt.conditions {
        if key.trim().is_empty() || value.trim().is_empty() {
            violations.push(format!("receipt 的条件 `{key}` 的键或值为空"));
        }
    }
    if let Some(execution_id) = &receipt.execution_id {
        if execution_id.trim().is_empty() {
            violations.push("receipt 的 execution_id 为空（带字段就必须有值；不填执行身份请省略字段）".to_string());
        }
    }
    let mut seen_artifacts: BTreeSet<(&str, &str)> = BTreeSet::new();
    for (index, artifact) in receipt.upstream.iter().enumerate() {
        for message in artifact.violations() {
            violations.push(format!("upstream[{index}].{message}"));
        }
        // digest 与 id 一起唯一定位一次产物：任一字段相同、另一字段相同即重复引用。
        if !seen_artifacts.insert((artifact.digest.as_str(), artifact.id.as_str())) {
            violations.push(format!(
                "upstream[{index}] 的 digest `{}` 与 id `{}` 组合重复",
                artifact.digest, artifact.id
            ));
        }
    }
    violations
}

/// Crystallization request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CrystallizeRequest {
    /// Schema id; must equal [`SCHEMA_CRYSTALLIZE_REQUEST`].
    pub schema: String,
    /// Execution receipts to mine.
    pub receipts: Vec<PlanReceipt>,
    /// Minimum support count for a proposal.
    pub threshold: usize,
    /// Operation versions resolved from the current catalog, keyed by operation id.
    #[serde(default)]
    pub operation_versions: BTreeMap<String, String>,
}

/// One receipt contributing to a proposal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CrystalLineage {
    /// Plan id of the contributing receipt.
    pub plan_id: String,
    /// Result id of the contributing receipt.
    pub result_id: String,
    /// Execution identity of the contributing receipt（回执缺省时缺席）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    /// Roots produced in that execution.
    pub roots: Vec<String>,
    /// Conditions observed in that execution.
    pub conditions: BTreeMap<String, String>,
    /// 贡献这条血缘的回执当时的 upstream 原样带入。
    ///
    /// 省略即视为空；不同执行的工件版本可以不同，support 属于每条贡献记录。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support: Vec<ArtifactRef>,
}

/// One proposed composition path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CrystalCandidate {
    /// Canonical structural path (deterministic JSON, no node ids).
    pub path: String,
    /// sha256 of `path`.
    pub digest: String,
    /// Number of receipts supporting this path.
    pub count: usize,
    /// Condition key -> value -> occurrence count.
    pub conditions: BTreeMap<String, BTreeMap<String, u64>>,
    /// Condition keys whose value varies across lineage; must stay explicit.
    pub conditioned: Vec<String>,
    /// Proposed definition; registration still requires static checks and adjudication.
    pub composition: CompositionDefinition,
    /// Every contributing receipt.
    pub lineage: Vec<CrystalLineage>,
}

/// Crystallization result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanCrystal {
    /// Schema id; must equal [`SCHEMA_PLAN_CRYSTAL`].
    pub schema: String,
    /// Support threshold used.
    pub threshold: usize,
    /// Proposals meeting the threshold.
    pub candidates: Vec<CrystalCandidate>,
    /// Path groups rejected for insufficient support.
    pub below_threshold: usize,
    /// Operation ids whose version was not supplied; such paths cannot be proposed.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn node_map(plan: &SharedPlan) -> BTreeMap<&str, &SharedNode> {
    plan.nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect()
}

fn ordering(plan: &SharedPlan, roots: &[String]) -> Result<Vec<String>, String> {
    fn visit(
        id: &str,
        nodes: &BTreeMap<&str, &SharedNode>,
        done: &mut BTreeSet<String>,
        temp: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) -> Result<(), String> {
        if done.contains(id) {
            return Ok(());
        }
        let node = nodes
            .get(id)
            .ok_or_else(|| format!("unknown node `{id}`"))?;
        if !temp.insert(id.to_string()) {
            return Err(format!("cycle at node `{id}`"));
        }
        for source in node.inputs.values() {
            if let Some(dep) = source.strip_prefix("cell:") {
                visit(dep, nodes, done, temp, order)?;
            }
        }
        temp.remove(id);
        done.insert(id.to_string());
        order.push(id.to_string());
        Ok(())
    }
    let nodes = node_map(plan);
    let mut done = BTreeSet::new();
    let mut temp = BTreeSet::new();
    let mut order = Vec::new();
    for root in roots {
        visit(root, &nodes, &mut done, &mut temp, &mut order)?;
    }
    Ok(order)
}

fn canonical_node(
    plan: &SharedPlan,
    id: &str,
    nodes: &BTreeMap<&str, &SharedNode>,
    stack: &mut BTreeSet<String>,
) -> Result<Value, String> {
    if !stack.insert(id.to_string()) {
        return Err(format!("cycle at node `{id}`"));
    }
    let node = nodes
        .get(id)
        .ok_or_else(|| format!("unknown node `{id}`"))?;
    let mut inputs = Vec::new();
    for (role, source) in &node.inputs {
        if let Some(dep) = source.strip_prefix("cell:") {
            inputs.push(json!({
                "role": role,
                "kind": "cell",
                "value": canonical_node(plan, dep, nodes, stack)?,
            }));
        } else if let Some(name) = source.strip_prefix("global:") {
            let schema = plan
                .globals
                .get(name)
                .map(|value| value.schema.clone())
                .ok_or_else(|| format!("node `{id}` references unknown global `{name}`"))?;
            inputs.push(json!({
                "role": role,
                "kind": "global",
                "schema": schema,
            }));
        } else {
            return Err(format!("node `{id}` has unsupported source `{source}`"));
        }
    }
    stack.remove(id);
    Ok(json!({
        "operation": node.operation,
        "semantic_key": node.semantic_key,
        "effect": node.effect,
        "output_schema": node.output_schema,
        "inputs": inputs,
    }))
}

/// Canonical structural signature: same operations, same edges, same schemas.
fn canonical_path(plan: &SharedPlan, roots: &[String]) -> Result<String, String> {
    let nodes = node_map(plan);
    let mut root_values = Vec::new();
    for root in roots {
        root_values.push(canonical_node(plan, root, &nodes, &mut BTreeSet::new())?);
    }
    serde_json::to_string(&root_values).map_err(|error| format!("cannot canonicalize path: {error}"))
}

fn digest(text: &str) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

/// Stable digest of a canonical crystal path; producers and checks share it.
pub fn path_digest(path: &str) -> String {
    digest(path)
}

fn receipt_roots(receipt: &PlanReceipt) -> Vec<String> {
    if receipt.result.roots.is_empty() {
        receipt.plan.roots.clone()
    } else {
        receipt.result.roots.clone()
    }
}

fn composition_id(path_digest_value: &str) -> String {
    format!("crystal.{}", path_digest_value.trim_start_matches("sha256:"))
}

fn composition_for(
    receipt: &PlanReceipt,
    path_digest_value: &str,
    versions: &BTreeMap<String, String>,
) -> Result<CompositionDefinition, String> {
    let plan = &receipt.plan;
    let roots = receipt_roots(receipt);
    let order = ordering(plan, &roots)?;
    let nodes = node_map(plan);
    let mut steps = Vec::new();
    let mut inputs = BTreeMap::new();
    let mut locked_operations = BTreeMap::new();
    for step_id in &order {
        let node = nodes
            .get(step_id.as_str())
            .ok_or_else(|| format!("unknown node `{step_id}`"))?;
        let mut step_inputs = BTreeMap::new();
        for (role, source) in &node.inputs {
            if let Some(dep) = source.strip_prefix("cell:") {
                let schema = nodes
                    .get(dep)
                    .map(|producer| producer.output_schema.clone())
                    .ok_or_else(|| format!("node `{step_id}` references unknown cell `{dep}`"))?;
                step_inputs.insert(
                    role.clone(),
                    InputValue::Named {
                        name: dep.to_string(),
                        schema,
                    },
                );
            } else if let Some(name) = source.strip_prefix("global:") {
                let schema = plan
                    .globals
                    .get(name)
                    .map(|value| value.schema.clone())
                    .ok_or_else(|| format!("node `{step_id}` references unknown global `{name}`"))?;
                inputs.entry(name.to_string()).or_insert_with(|| Port {
                    name: name.to_string(),
                    schema: schema.clone(),
                    description: "crystallized input declared by the execution receipts".into(),
                    required: true,
                });
                step_inputs.insert(
                    role.clone(),
                    InputValue::Named {
                        name: name.to_string(),
                        schema,
                    },
                );
            } else {
                return Err(format!(
                    "node `{step_id}` has unsupported source `{source}`"
                ));
            }
        }
        locked_operations.insert(
            node.operation.clone(),
            versions
                .get(&node.operation)
                .cloned()
                .ok_or_else(|| format!("operation `{}` has no resolved version", node.operation))?,
        );
        steps.push(CompositionStep {
            id: step_id.clone(),
            operation: node.operation.clone(),
            inputs: step_inputs,
        });
    }
    // A single retained root is a typed producer: declaring its schema is what lets the
    // proposal re-enter `capability plan`/`closure` after the user registers it. Multiple
    // roots stay an FC1 result envelope.
    let typed_output = if roots.len() == 1 {
        nodes
            .get(roots[0].as_str())
            .map(|node| TypedOutput {
                step: roots[0].clone(),
                schema: node.output_schema.clone(),
            })
    } else {
        None
    };
    Ok(CompositionDefinition {
        schema: SCHEMA_COMPONENT_DEFINITION.into(),
        id: composition_id(path_digest_value),
        version: "1".into(),
        inputs: inputs.into_values().collect(),
        steps,
        outputs: roots,
        locked_operations,
        typed_output,
    })
}

/// Mine repeated paths from execution receipts.
pub fn crystallize(request: &CrystallizeRequest) -> PlanCrystal {
    let mut groups: BTreeMap<String, Vec<&PlanReceipt>> = BTreeMap::new();
    let mut skipped_incomplete = 0usize;
    let mut rejected: Vec<Value> = Vec::new();
    for receipt in &request.receipts {
        let violations = receipt_violations(receipt);
        if !violations.is_empty() {
            rejected.push(json!({
                "plan_id": receipt.plan.id,
                "violations": violations,
            }));
            continue;
        }
        if !receipt.result.complete {
            skipped_incomplete += 1;
            continue;
        }
        let roots = receipt_roots(receipt);
        match canonical_path(&receipt.plan, &roots) {
            Ok(path) => groups.entry(path).or_default().push(receipt),
            Err(_) => skipped_incomplete += 1,
        }
    }
    let mut candidates = Vec::new();
    let mut below_threshold = 0usize;
    let mut unresolved = BTreeSet::new();
    let mut duplicate_execution_receipts = 0usize;
    for (path, receipts) in groups {
        // 同一 execution_id 的重复回执只计一次：重试 / 恢复重读不是新的执行。
        // 无 execution_id 的回执按内容摘要天然互异（结构身份），全部保留。
        let mut seen_executions: BTreeSet<String> = BTreeSet::new();
        let mut kept_receipts: Vec<&PlanReceipt> = Vec::new();
        for receipt in &receipts {
            match &receipt.execution_id {
                Some(execution_id) => {
                    if seen_executions.insert(execution_id.clone()) {
                        kept_receipts.push(receipt);
                    } else {
                        duplicate_execution_receipts += 1;
                    }
                }
                None => kept_receipts.push(receipt),
            }
        }
        let receipts = kept_receipts;
        // 阈值按执行身份去重后的保留回执数判断：组内重复 execution_id 不得伪造支持度。
        // 先去重、后判阈值；无重复 execution_id 的组结果不变。
        if receipts.len() < request.threshold {
            below_threshold += 1;
            continue;
        }
        // Version drift splits groups structurally; a missing version cannot be
        // locked, so the path is refused and named instead of silently proposed.
        let roots = receipt_roots(receipts[0]);
        let Ok(order) = ordering(&receipts[0].plan, &roots) else {
            skipped_incomplete += 1;
            continue;
        };
        let nodes = node_map(&receipts[0].plan);
        for id in &order {
            if let Some(node) = nodes.get(id.as_str()) {
                let resolved = request
                    .operation_versions
                    .get(&node.operation)
                    .map(|version| !version.trim().is_empty())
                    .unwrap_or(false);
                if !resolved {
                    unresolved.insert(node.operation.clone());
                }
            }
        }
        let path_value = path_digest(&path);
        let Ok(composition) = composition_for(receipts[0], &path_value, &request.operation_versions)
        else {
            continue;
        };
        let mut conditions: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        for receipt in &receipts {
            for (key, value) in &receipt.conditions {
                *conditions
                    .entry(key.clone())
                    .or_default()
                    .entry(value.clone())
                    .or_insert(0) += 1;
            }
        }
        let conditioned: Vec<String> = conditions
            .iter()
            .filter(|(_, values)| values.len() > 1)
            .map(|(key, _)| key.clone())
            .collect();
        candidates.push(CrystalCandidate {
            path,
            digest: path_value,
            count: receipts.len(),
            conditions,
            conditioned,
            composition,
            lineage: receipts
                .iter()
                .map(|receipt| CrystalLineage {
                    plan_id: receipt.plan.id.clone(),
                    result_id: receipt.result.id.clone(),
                    execution_id: receipt.execution_id.clone(),
                    roots: receipt_roots(receipt),
                    conditions: receipt.conditions.clone(),
                    support: receipt.upstream.clone(),
                })
                .collect(),
        });
    }
    let mut meta = Map::new();
    meta.insert("receipts".into(), Value::from(request.receipts.len() as u64));
    meta.insert("skipped".into(), Value::from(skipped_incomplete as u64));
    meta.insert(
        "duplicate_execution_receipts".into(),
        Value::from(duplicate_execution_receipts as u64),
    );
    if !unresolved.is_empty() {
        meta.insert(
            "unresolved_candidates".into(),
            Value::from(unresolved.len() as u64),
        );
    }
    if !rejected.is_empty() {
        meta.insert("rejected_receipts".into(), Value::Array(rejected));
    }
    meta.insert(
        "rule".into(),
        Value::from(
            "结晶是提案：输入必须是合约合法的 atlas.shared_plan_receipt/1；注册仍需 composition 静态校验 + plan law + 用户裁定",
        ),
    );
    PlanCrystal {
        schema: SCHEMA_PLAN_CRYSTAL.into(),
        threshold: request.threshold,
        candidates,
        below_threshold,
        unresolved: unresolved.into_iter().collect(),
        meta,
    }
}

#[cfg(test)]
mod tests;
