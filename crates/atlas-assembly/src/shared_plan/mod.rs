//! Shared typed-cell plans: explicit demand DAG + content-keyed cache.
//!
//! This is a composition runner, not a component: cells are typed values and
//! nodes invoke catalog operations through the existing uniform interface.
//! It never calls another component directly, never executes actions, and
//! never turns a missing/undetermined result into a cached value.

use crate::{Catalog, OperationResult, ResultStatus, TypedValue};
use atlas_store::Store;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub use atlas_assembly_contract::shared_plan::{
    DerivationRecord, SemanticIdentity, SharedDerivation, SharedNode, SharedPlan, SharedPlanResult,
    SharedStepResult, NODE_KIND_CATALOG, NODE_KIND_WORKER, SCHEMA_SHARED_PLAN,
    SCHEMA_SHARED_PLAN_RESULT,
};

mod cache;
mod derivation;
mod worker;

pub use cache::SCHEMA_SHARED_CACHE;
use cache::{
    cache_entry_bytes, digest_bytes, digest_json, load_cache, save_cache, status_name, CacheEntry,
};
use derivation::try_derivations;
pub use worker::{SharedWorkerExecutor, WorkerBridge, WorkerCall};

/// 一个节点输入解析结果：要么装配完成，要么具名阻塞。
enum InputResolution {
    /// 全部输入已按既有规则解析。
    Resolved {
        /// 角色 -> 类型化值。
        values: BTreeMap<String, TypedValue>,
        /// 角色 -> 参与缓存键的来源标记。
        source_keys: BTreeMap<String, String>,
    },
    /// 无法装配输入，携带具名原因。
    Blocked(String),
}

/// 按既有 `global:<name>` / `cell:<id>` 规则装配一个节点的输入。
///
/// 与运行器原有内联逻辑逐字一致：缺 global、依赖未就绪、global override
/// schema 不符都返回 `Blocked`；依赖缺输出或键、摘要失败返回 `Err`，整轮失败。
/// 该函数只装配输入，不执行任何操作。
fn resolve_inputs(
    node: &SharedNode,
    plan: &SharedPlan,
    overrides: &BTreeMap<String, TypedValue>,
    steps: &BTreeMap<String, SharedStepResult>,
    key_by_node: &BTreeMap<String, String>,
) -> Result<InputResolution, String> {
    let mut inputs = BTreeMap::new();
    let mut source_keys = BTreeMap::new();
    for (role, source) in &node.inputs {
        if let Some(name) = source.strip_prefix("global:") {
            match plan.globals.get(name) {
                Some(declared) => match overrides.get(name) {
                    Some(value) if value.schema != declared.schema => {
                        return Ok(InputResolution::Blocked(format!(
                            "global `{name}` override schema {} does not match declared {}",
                            value.schema, declared.schema
                        )));
                    }
                    Some(value) => {
                        source_keys.insert(
                            role.clone(),
                            format!("global:{name}:{}", digest_json(value)?),
                        );
                        inputs.insert(role.clone(), value.clone());
                    }
                    None => {
                        source_keys.insert(
                            role.clone(),
                            format!("global:{name}:{}", digest_json(declared)?),
                        );
                        inputs.insert(role.clone(), declared.clone());
                    }
                },
                None => return Ok(InputResolution::Blocked(format!("missing global `{name}`"))),
            }
        } else if let Some(dep) = source.strip_prefix("cell:") {
            match steps.get(dep) {
                Some(result) if matches!(result.status.as_str(), "ready" | "cached") => {
                    let value = result
                        .output
                        .clone()
                        .ok_or_else(|| format!("ready dependency `{dep}` lacks output"))?;
                    let dep_key = key_by_node
                        .get(dep)
                        .cloned()
                        .ok_or_else(|| format!("dependency `{dep}` lacks cache key"))?;
                    source_keys.insert(role.clone(), format!("cell:{dep}:{dep_key}"));
                    inputs.insert(role.clone(), value);
                }
                other => {
                    return Ok(InputResolution::Blocked(format!(
                        "dependency `{dep}` is {}",
                        other
                            .map(|result| result.status.as_str())
                            .unwrap_or("absent")
                    )))
                }
            }
        }
    }
    Ok(InputResolution::Resolved {
        values: inputs,
        source_keys,
    })
}

fn cell_deps(node: &SharedNode) -> Result<Vec<String>, String> {
    let mut deps = BTreeSet::new();
    for source in node.inputs.values() {
        if let Some(id) = source.strip_prefix("cell:") {
            if id.is_empty() {
                return Err(format!("node {} has an empty cell reference", node.id));
            }
            deps.insert(id.to_string());
        } else if !source.starts_with("global:") {
            return Err(format!(
                "node {} input `{}` must be global:<name> or cell:<id>",
                node.id, source
            ));
        }
    }
    Ok(deps.into_iter().collect())
}

fn ordering(plan: &SharedPlan, roots: &[String]) -> Result<Vec<String>, String> {
    let nodes: BTreeMap<&str, &SharedNode> = plan
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    if nodes.len() != plan.nodes.len() {
        return Err("duplicate node id".into());
    }
    let mut done = BTreeSet::new();
    let mut temp = BTreeSet::new();
    let mut order = Vec::new();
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
        for dep in cell_deps(node)? {
            visit(&dep, nodes, done, temp, order)?;
        }
        temp.remove(id);
        done.insert(id.to_string());
        order.push(id.to_string());
        Ok(())
    }
    for root in roots {
        visit(root, &nodes, &mut done, &mut temp, &mut order)?;
    }
    Ok(order)
}

/// Merge several shared plans into one demand graph.
///
/// Two nodes collapse into one cell only when operation, effect, output schema,
/// cacheability and every resolved input source match. Roots are unioned, and
/// globals with the same name must carry the same typed value. The merge never
/// invents a global, reorders a dependency or executes an operation; a plan
/// that violates these rules is rejected before execution.
pub fn merge_shared_plans(plans: &[SharedPlan]) -> Result<SharedPlan, String> {
    merge_shared_plans_indexed(plans).map(|(merged, _)| merged)
}

/// `(plan id, local root node id)` → root node id in the merged graph.
/// Different plans may use the same local ids or produce the same schema.
pub type SharedRootIndex = BTreeMap<(String, String), String>;

/// Merge with the same structural rules as [`merge_shared_plans`], retaining
/// the root correspondence at the point where each local node is resolved.
pub fn merge_shared_plans_indexed(
    plans: &[SharedPlan],
) -> Result<(SharedPlan, SharedRootIndex), String> {
    let mut root_index = SharedRootIndex::new();
    if plans.is_empty() {
        return Err("cannot merge zero shared plans".into());
    }
    // Canonical node ids must not depend on caller order, otherwise the same
    // target set would produce different cache keys per invocation.
    let mut ordered: Vec<&SharedPlan> = plans.iter().collect();
    ordered.sort_by(|left, right| left.id.cmp(&right.id));
    for pair in ordered.windows(2) {
        if pair[0].id == pair[1].id && pair[0] != pair[1] {
            return Err(format!(
                "plans with different content share plan id `{}`",
                pair[0].id
            ));
        }
    }
    let mut globals: BTreeMap<String, TypedValue> = BTreeMap::new();
    let mut canonical: BTreeMap<String, String> = BTreeMap::new();
    let mut nodes: Vec<SharedNode> = Vec::new();
    let mut roots: Vec<String> = Vec::new();
    let mut seen_roots: BTreeSet<String> = BTreeSet::new();
    let mut ids: BTreeMap<(usize, String), String> = BTreeMap::new();

    for (plan_index, plan) in ordered.iter().enumerate() {
        if plan.schema != SCHEMA_SHARED_PLAN {
            return Err(format!(
                "plan `{}` has schema `{}`, expected {SCHEMA_SHARED_PLAN}",
                plan.id, plan.schema
            ));
        }
        if !plan.derivations.is_empty() {
            return Err(format!(
                "plan `{}` carries explicit derivations; merging them would remap audited cache keys, so merge is rejected",
                plan.id
            ));
        }
        for (name, value) in &plan.globals {
            match globals.get(name) {
                Some(existing) if existing != value => {
                    return Err(format!(
                        "global `{name}` has conflicting typed values across merged plans"
                    ));
                }
                Some(_) => {}
                None => {
                    globals.insert(name.clone(), value.clone());
                }
            }
        }
        for node in &plan.nodes {
            if ids.contains_key(&(plan_index, node.id.clone())) {
                return Err(format!(
                    "plan `{}` declares node `{}` twice",
                    plan.id, node.id
                ));
            }
            let mut resolved = BTreeMap::new();
            for (role, source) in &node.inputs {
                let target = if source.starts_with("global:") {
                    source.clone()
                } else if let Some(dep) = source.strip_prefix("cell:") {
                    let mapped = ids.get(&(plan_index, dep.to_string())).ok_or_else(|| {
                        format!(
                            "node `{}` references `cell:{dep}` before it is defined",
                            node.id
                        )
                    })?;
                    format!("cell:{mapped}")
                } else {
                    return Err(format!(
                        "node `{}` input `{role}` source `{source}` must be global:<name> or cell:<id>",
                        node.id
                    ));
                };
                resolved.insert(role.clone(), target);
            }
            let cacheable = !node.semantic_key.trim().is_empty();
            let signature = serde_json::to_string(&(
                &node.operation,
                &node.effect,
                &node.output_schema,
                &resolved,
                cacheable,
                &node.semantic,
            ))
            .map_err(|error| format!("cannot canonicalize node `{}`: {error}", node.id))?;
            let id = match canonical.get(&signature) {
                Some(id) => {
                    if let Some(existing) = nodes.iter().find(|candidate| &candidate.id == id) {
                        if existing.kind != node.kind {
                            return Err(format!(
                                "node `{}` 与已合并节点 `{}` 的字段 kind 不同（{} vs {}），不能合并",
                                node.id, existing.id, existing.kind, node.kind
                            ));
                        }
                    }
                    id.clone()
                }
                None => {
                    let id = format!("n{}", nodes.len() + 1);
                    nodes.push(SharedNode {
                        id: id.clone(),
                        operation: node.operation.clone(),
                        kind: node.kind.clone(),
                        effect: node.effect.clone(),
                        inputs: resolved,
                        semantic_key: if cacheable {
                            format!(
                                "shared-merge:{}:{}",
                                node.operation,
                                digest_bytes(signature.as_bytes())
                            )
                        } else {
                            String::new()
                        },
                        semantic: node.semantic.clone(),
                        output_schema: node.output_schema.clone(),
                    });
                    canonical.insert(signature, id.clone());
                    id
                }
            };
            ids.insert((plan_index, node.id.clone()), id);
        }
        for root in &plan.roots {
            let mapped = ids
                .get(&(plan_index, root.clone()))
                .ok_or_else(|| format!("plan `{}` root `{root}` is not a node", plan.id))?
                .clone();
            root_index.insert((plan.id.clone(), root.clone()), mapped.clone());
            if seen_roots.insert(mapped.clone()) {
                roots.push(mapped);
            }
        }
    }
    if roots.is_empty() {
        return Err("merged plan has no roots".into());
    }
    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut stack = roots.clone();
    {
        let by_id: BTreeMap<&str, &SharedNode> =
            nodes.iter().map(|node| (node.id.as_str(), node)).collect();
        while let Some(id) = stack.pop() {
            if !reachable.insert(id.clone()) {
                continue;
            }
            if let Some(node) = by_id.get(id.as_str()) {
                for source in node.inputs.values() {
                    if let Some(dep) = source.strip_prefix("cell:") {
                        stack.push(dep.to_string());
                    }
                }
            }
        }
    }
    nodes.retain(|node| reachable.contains(&node.id));
    let merged = SharedPlan {
        schema: SCHEMA_SHARED_PLAN.into(),
        id: format!(
            "merge:{}",
            ordered
                .iter()
                .map(|plan| plan.id.as_str())
                .collect::<Vec<_>>()
                .join("+")
        ),
        globals,
        nodes,
        derivations: Vec::new(),
        roots,
    };
    Ok((merged, root_index))
}

/// Execute the requested roots of a shared plan.
///
/// `store` is passed to catalog operations exactly as `component compose` does.
/// `cache_path` is a JSON manifest of semantic key -> typed value. If absent,
/// the run still shares values within the invocation but does not persist them.
pub fn run_shared_plan(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_options(catalog, store, plan, roots, cache_path, None)
}

/// Execute with an optional persistent-cache entry bound.
///
/// `cache_max_entries` keeps at most that many entries after the run, evicting
/// the least recently used first (ties broken by key). `None` keeps every
/// entry. The bound only applies when a persistent cache path is used.
pub fn run_shared_plan_with_options(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_options_and_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        None,
    )
}

/// 使用可选缓存条数上限和调用方注入的只读 worker 桥执行共享计划。
pub fn run_shared_plan_with_options_and_bridge(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_worker_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        None,
        bridge,
    )
}

/// Execute with both entry-count and byte budgets on the persistent cache.
///
/// The byte estimate includes the cached value, its provenance, and the
/// semantic identity. When the budget cannot fit even one entry, that entry is
/// dropped instead of silently exceeding the bound.
pub fn run_shared_plan_with_cache_budget(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
) -> Result<SharedPlanResult, String> {
    run_plan_internal(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        cache_max_bytes,
        &BTreeMap::new(),
        true,
    )
}

/// 使用调用方注入的只读纯 worker 执行器桥执行共享计划。
///
/// 参数依次与 [`run_shared_plan_with_cache_budget`] 相同，并在末尾追加
/// `bridge`：只有 `kind = "worker"` 的节点经该桥执行。运行器不假设 worker
/// 幂等或确定；worker 输出的证据等级由调用方声明。未注入桥、worker 节点
/// 不是 `read` 效果或节点字段违规时，该节点具名为 `blocked`，不产出数值；
/// `kind = "catalog"` 节点走原有路径，与未使用桥时逐字一致。
///
/// 本入口只覆盖运行器层：CLI 任务运行器与 `PlanReceipt` 的 upstream 登记由
/// 调用方后续接线，本函数不写入任何登记。
pub fn run_shared_plan_with_worker_bridge(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<SharedPlanResult, String> {
    run_plan_internal_with_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        cache_max_bytes,
        &BTreeMap::new(),
        true,
        bridge,
    )
}

/// Execute one plan, optionally replacing declared globals with values read
/// from an audited cache entry. Nested derivation runs pass `false` so a
/// derivation cannot recursively consume another derivation's cache key.
fn run_plan_internal(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
    overrides: &BTreeMap<String, TypedValue>,
    allow_derivations: bool,
) -> Result<SharedPlanResult, String> {
    run_plan_internal_with_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        cache_max_bytes,
        overrides,
        allow_derivations,
        None,
    )
}

/// 内部执行入口，可携带调用方注入的只读纯 worker 桥。
///
/// `bridge = None` 时 worker 节点全部具名为 blocked 的缺桥步骤；嵌套推导传入
/// `None`，因此推导子计划不能借桥执行 worker。
fn run_plan_internal_with_bridge(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
    overrides: &BTreeMap<String, TypedValue>,
    allow_derivations: bool,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<SharedPlanResult, String> {
    if plan.schema != SCHEMA_SHARED_PLAN {
        return Err(format!(
            "expected {SCHEMA_SHARED_PLAN}, got {}",
            plan.schema
        ));
    }
    if roots.is_empty() {
        return Err("shared plan has no roots".into());
    }
    let order = ordering(plan, roots)?;
    let nodes: BTreeMap<&str, &SharedNode> = plan
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let mut cache = load_cache(cache_path)?;
    let mut steps: BTreeMap<String, SharedStepResult> = BTreeMap::new();
    let mut key_by_node: BTreeMap<String, String> = BTreeMap::new();
    let mut local_cache: BTreeMap<String, CacheEntry> = BTreeMap::new();
    let mut evaluations = 0;
    let mut cache_hits = 0;

    for id in &order {
        let node = nodes[id.as_str()];
        let violations = node.node_violations();
        if !violations.is_empty() {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "blocked".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some(format!("node `{id}` 违规：{}", violations.join("; "))),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        }
        if node.kind == NODE_KIND_WORKER {
            if node.effect != "read" {
                steps.insert(
                    id.clone(),
                    SharedStepResult {
                        status: "blocked".into(),
                        operation: node.operation.clone(),
                        provenance: None,
                        output: None,
                        key: None,
                        reason: Some(format!(
                            "worker 节点 `{id}` 缺少只读纯性：effect=`{}`，只允许 read",
                            node.effect
                        )),
                        hit_kind: None,
                        derivation: None,
                    },
                );
                continue;
            }
            let Some(bridge) = bridge else {
                steps.insert(
                    id.clone(),
                    SharedStepResult {
                        status: "blocked".into(),
                        operation: node.operation.clone(),
                        provenance: None,
                        output: None,
                        key: None,
                        reason: Some(format!(
                            "worker 节点 `{id}` 缺少 bridge：调用方未注入只读纯 worker 执行器"
                        )),
                        hit_kind: None,
                        derivation: None,
                    },
                );
                continue;
            };
            let (inputs, source_keys) =
                match resolve_inputs(node, plan, overrides, &steps, &key_by_node)? {
                    InputResolution::Blocked(reason) => {
                        steps.insert(
                            id.clone(),
                            SharedStepResult {
                                status: "blocked".into(),
                                operation: node.operation.clone(),
                                provenance: None,
                                output: None,
                                key: None,
                                reason: Some(reason),
                                hit_kind: None,
                                derivation: None,
                            },
                        );
                        continue;
                    }
                    InputResolution::Resolved {
                        values,
                        source_keys,
                    } => (values, source_keys),
                };
            let key = if node.semantic_key.trim().is_empty() || node.semantic.is_none() {
                None
            } else {
                Some(digest_json(&serde_json::json!({
                    "semantic_key": node.semantic_key,
                    "kind": NODE_KIND_WORKER,
                    "operation": node.operation,
                    "output_schema": node.output_schema,
                    "inputs": source_keys,
                }))?)
            };
            if let Some(key) = &key {
                let tick = cache.access_counter;
                if let Some(entry) = cache.entries.get_mut(key) {
                    if entry.value.schema == node.output_schema {
                        entry.last_used = tick;
                        let entry = entry.clone();
                        key_by_node.insert(id.clone(), key.clone());
                        steps.insert(
                            id.clone(),
                            SharedStepResult {
                                status: "cached".into(),
                                operation: node.operation.clone(),
                                provenance: entry.provenance.clone(),
                                output: Some(entry.value),
                                key: Some(key.clone()),
                                reason: None,
                                hit_kind: Some("exact".into()),
                                derivation: None,
                            },
                        );
                        cache_hits += 1;
                        continue;
                    }
                }
            }
            let call = WorkerCall {
                op: node.operation.clone(),
                inputs,
                output_schema: node.output_schema.clone(),
            };
            match bridge(&call) {
                Ok(output) => {
                    if output.schema != node.output_schema {
                        steps.insert(
                            id.clone(),
                            SharedStepResult {
                                status: "schema_mismatch".into(),
                                operation: node.operation.clone(),
                                provenance: None,
                                output: None,
                                key: None,
                                reason: Some(format!(
                                    "worker `{}` 返回 {}，期望 {}",
                                    node.operation, output.schema, node.output_schema
                                )),
                                hit_kind: None,
                                derivation: None,
                            },
                        );
                        continue;
                    }
                    let provenance = serde_json::json!({
                        "bridge": "caller_injected_worker_bridge",
                        "op": node.operation,
                    });
                    if let Some(key) = &key {
                        cache.entries.insert(
                            key.clone(),
                            CacheEntry {
                                value: output.clone(),
                                provenance: Some(provenance.clone()),
                                semantic: node.semantic.clone(),
                                last_used: cache.access_counter,
                            },
                        );
                        key_by_node.insert(id.clone(), key.clone());
                    } else {
                        key_by_node.insert(id.clone(), format!("uncached:{id}"));
                    }
                    steps.insert(
                        id.clone(),
                        SharedStepResult {
                            status: "ready".into(),
                            operation: node.operation.clone(),
                            provenance: Some(provenance),
                            output: Some(output),
                            key,
                            reason: None,
                            hit_kind: Some("computed".into()),
                            derivation: None,
                        },
                    );
                    evaluations += 1;
                }
                Err(error) => {
                    steps.insert(
                        id.clone(),
                        SharedStepResult {
                            status: "worker_failed".into(),
                            operation: node.operation.clone(),
                            provenance: None,
                            output: None,
                            key: None,
                            reason: Some(format!("worker 节点 `{id}` 执行失败：{error}")),
                            hit_kind: None,
                            derivation: None,
                        },
                    );
                }
            }
            continue;
        }
        if node.effect != "read" {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "action_rejected".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some("shared plans only auto-execute @effect=read nodes".into()),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        }
        let Some(operation) = catalog.operation(&node.operation) else {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "unknown_operation".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some(format!(
                        "operation `{}` is not in the catalog",
                        node.operation
                    )),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        };
        if !operation.read_only {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "action_rejected".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some(format!("operation `{}` is not read-only", node.operation)),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        }
        if !operation.deterministic {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "nondeterministic_rejected".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some(format!(
                    "operation `{}` is not deterministic; shared plans require reproducible cells",
                    node.operation
                )),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        }
        let mut inputs = BTreeMap::new();
        let mut source_keys = BTreeMap::new();
        let mut blocked = None;
        for (role, source) in &node.inputs {
            if let Some(name) = source.strip_prefix("global:") {
                match plan.globals.get(name) {
                    Some(declared) => match overrides.get(name) {
                        Some(value) if value.schema != declared.schema => {
                            blocked = Some(format!(
                                "global `{name}` override schema {} does not match declared {}",
                                value.schema, declared.schema
                            ));
                        }
                        Some(value) => {
                            source_keys.insert(
                                role.clone(),
                                format!("global:{name}:{}", digest_json(value)?),
                            );
                            inputs.insert(role.clone(), value.clone());
                        }
                        None => {
                            source_keys.insert(
                                role.clone(),
                                format!("global:{name}:{}", digest_json(declared)?),
                            );
                            inputs.insert(role.clone(), declared.clone());
                        }
                    },
                    None => blocked = Some(format!("missing global `{name}`")),
                }
            } else if let Some(dep) = source.strip_prefix("cell:") {
                match steps.get(dep) {
                    Some(result) if matches!(result.status.as_str(), "ready" | "cached") => {
                        let value = result
                            .output
                            .clone()
                            .ok_or_else(|| format!("ready dependency `{dep}` lacks output"))?;
                        let dep_key = key_by_node
                            .get(dep)
                            .cloned()
                            .ok_or_else(|| format!("dependency `{dep}` lacks cache key"))?;
                        source_keys.insert(role.clone(), format!("cell:{dep}:{dep_key}"));
                        inputs.insert(role.clone(), value);
                    }
                    other => {
                        blocked = Some(format!(
                            "dependency `{dep}` is {}",
                            other.map(|r| r.status.as_str()).unwrap_or("absent")
                        ))
                    }
                }
            }
            if blocked.is_some() {
                break;
            }
        }
        if let Some(reason) = blocked {
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "blocked".into(),
                    operation: node.operation.clone(),
                    provenance: None,
                    output: None,
                    key: None,
                    reason: Some(reason),
                    hit_kind: None,
                    derivation: None,
                },
            );
            continue;
        }

        let key = if node.semantic_key.trim().is_empty() {
            None
        } else {
            let key_material = serde_json::json!({
                "semantic_key": node.semantic_key,
                "operation": node.operation,
                "operation_version": operation.version,
                "output_schema": node.output_schema,
                "inputs": source_keys,
            });
            Some(digest_json(&key_material)?)
        };
        let local_key = if key.is_none() {
            let key_material = serde_json::json!({
                "operation": node.operation,
                "operation_version": operation.version,
                "output_schema": node.output_schema,
                "inputs": source_keys,
            });
            Some(digest_json(&key_material)?)
        } else {
            None
        };
        if let Some(local) = &local_key {
            if let Some(entry) = local_cache.get(local) {
                if entry.value.schema == node.output_schema {
                    key_by_node.insert(id.clone(), format!("local:{local}"));
                    steps.insert(
                        id.clone(),
                        SharedStepResult {
                            status: "cached".into(),
                            operation: node.operation.clone(),
                            provenance: entry.provenance.clone(),
                            output: Some(entry.value.clone()),
                            key: Some(format!("local:{local}")),
                            reason: None,
                            hit_kind: Some("local".into()),
                            derivation: None,
                        },
                    );
                    cache_hits += 1;
                    continue;
                }
            }
        }
        if let Some(key) = &key {
            let tick = cache.access_counter;
            if let Some(entry) = cache.entries.get_mut(key) {
                if entry.value.schema == node.output_schema {
                    entry.last_used = tick;
                    let entry = entry.clone();
                    key_by_node.insert(id.clone(), key.clone());
                    steps.insert(
                        id.clone(),
                        SharedStepResult {
                            status: "cached".into(),
                            operation: node.operation.clone(),
                            provenance: entry.provenance.clone(),
                            output: Some(entry.value),
                            key: Some(key.clone()),
                            reason: None,
                            hit_kind: Some("exact".into()),
                            derivation: None,
                        },
                    );
                    cache_hits += 1;
                    continue;
                }
            }
        }

        let mut derivation_rejections: Vec<String> = Vec::new();
        if allow_derivations {
            if let (Some(request), Some(key)) = (&node.semantic, &key) {
                match try_derivations(catalog, store, &plan.derivations, node, request, &cache) {
                    Ok(hit) => {
                        cache.entries.insert(
                            key.clone(),
                            CacheEntry {
                                value: hit.value.clone(),
                                provenance: Some(hit.provenance.clone()),
                                semantic: Some(request.clone()),
                                last_used: cache.access_counter,
                            },
                        );
                        key_by_node.insert(id.clone(), key.clone());
                        steps.insert(
                            id.clone(),
                            SharedStepResult {
                                status: "cached".into(),
                                operation: node.operation.clone(),
                                provenance: Some(hit.provenance),
                                output: Some(hit.value),
                                key: Some(key.clone()),
                                reason: None,
                                hit_kind: Some("derived".into()),
                                derivation: Some(hit.record),
                            },
                        );
                        cache_hits += 1;
                        continue;
                    }
                    Err(reasons) => derivation_rejections = reasons,
                }
            }
        }

        let result: OperationResult = catalog.invoke_with_store(&node.operation, &inputs, store);
        let status = status_name(&result.status);
        let provenance = if result.provenance.is_null() {
            None
        } else {
            Some(result.provenance.clone())
        };
        if result.status == ResultStatus::Ready {
            let output = result.output.ok_or_else(|| {
                format!(
                    "operation `{}` returned ready without a value",
                    node.operation
                )
            })?;
            if output.schema != node.output_schema {
                steps.insert(
                    id.clone(),
                    SharedStepResult {
                        status: "schema_mismatch".into(),
                        operation: node.operation.clone(),
                        provenance: provenance.clone(),
                        output: None,
                        key: None,
                        reason: Some(format!(
                            "operation returned {}, expected {}",
                            output.schema, node.output_schema
                        )),
                        hit_kind: None,
                        derivation: None,
                    },
                );
                continue;
            }
            if let Some(key) = key.clone() {
                cache.entries.insert(
                    key.clone(),
                    CacheEntry {
                        value: output.clone(),
                        provenance: provenance.clone(),
                        semantic: node.semantic.clone(),
                        last_used: cache.access_counter,
                    },
                );
                key_by_node.insert(id.clone(), key);
            } else if let Some(local) = &local_key {
                local_cache.insert(
                    local.clone(),
                    CacheEntry {
                        value: output.clone(),
                        provenance: provenance.clone(),
                        semantic: node.semantic.clone(),
                        last_used: cache.access_counter,
                    },
                );
                key_by_node.insert(id.clone(), format!("local:{local}"));
            } else {
                key_by_node.insert(id.clone(), format!("uncached:{id}"));
            }
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: "ready".into(),
                    operation: node.operation.clone(),
                    provenance,
                    output: Some(output),
                    key,
                    reason: None,
                    hit_kind: Some("computed".into()),
                    derivation: None,
                },
            );
            evaluations += 1;
        } else {
            let mut reason = result.issues.first().map(|issue| issue.message.clone());
            if !derivation_rejections.is_empty() {
                let suffix = format!("derivation rejected: {}", derivation_rejections.join("; "));
                reason = Some(match reason {
                    Some(existing) => format!("{existing}; {suffix}"),
                    None => suffix,
                });
            }
            steps.insert(
                id.clone(),
                SharedStepResult {
                    status: status.into(),
                    operation: node.operation.clone(),
                    provenance,
                    output: None,
                    key,
                    reason,
                    hit_kind: None,
                    derivation: None,
                },
            );
        }
    }

    if let Some(max) = cache_max_entries {
        if max > 0 && cache.entries.len() > max {
            let mut order: Vec<(String, u64)> = cache
                .entries
                .iter()
                .map(|(key, entry)| (key.clone(), entry.last_used))
                .collect();
            order.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
            let remove = cache.entries.len() - max;
            for (key, _) in order.into_iter().take(remove) {
                cache.entries.remove(&key);
            }
        }
    }
    if let Some(max_bytes) = cache_max_bytes {
        if max_bytes > 0 {
            let mut bytes: usize = cache.entries.values().map(cache_entry_bytes).sum();
            if bytes > max_bytes {
                let mut order: Vec<(String, u64)> = cache
                    .entries
                    .iter()
                    .map(|(key, entry)| (key.clone(), entry.last_used))
                    .collect();
                order
                    .sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
                for (key, _) in order {
                    if bytes <= max_bytes {
                        break;
                    }
                    if let Some(entry) = cache.entries.remove(&key) {
                        bytes = bytes.saturating_sub(cache_entry_bytes(&entry));
                    }
                }
            }
        }
    }
    save_cache(cache_path, &cache)?;
    let complete = roots.iter().all(|root| {
        steps
            .get(root)
            .map(|step| matches!(step.status.as_str(), "ready" | "cached"))
            .unwrap_or(false)
    });
    let root_schemas = roots
        .iter()
        .filter_map(|root| {
            nodes
                .get(root.as_str())
                .map(|node| (root.clone(), node.output_schema.clone()))
        })
        .collect();
    Ok(SharedPlanResult {
        schema: SCHEMA_SHARED_PLAN_RESULT.into(),
        id: plan.id.clone(),
        complete,
        evaluations,
        cache_hits,
        roots: roots.to_vec(),
        root_schemas,
        source_session: None,
        input_sources: BTreeMap::new(),
        code_version: option_env!("ATLAS_CODE_VERSION").map(Into::into),
        steps,
    })
}

#[cfg(test)]
mod cache_version_tests;

#[cfg(test)]
mod worker_bridge_tests {
    use super::*;
    use crate::{operation, operation_result_ready, Component, ComponentAdapter, Operation};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Arithmetic;

    impl ComponentAdapter for Arithmetic {
        fn component(&self) -> Component {
            Component {
                id: "arithmetic".into(),
                version: "1".into(),
                operations: vec![
                    operation(
                        "arithmetic",
                        "add",
                        &[
                            ("a", "atlas.value.scalar/1", "left"),
                            ("b", "atlas.value.scalar/1", "right"),
                        ],
                        ("sum", "atlas.value.scalar/1", "sum"),
                        true,
                        None,
                    ),
                    operation(
                        "arithmetic",
                        "scale",
                        &[
                            ("value", "atlas.value.scalar/1", "input"),
                            ("factor", "atlas.value.scalar/1", "scale"),
                        ],
                        ("product", "atlas.value.scalar/1", "product"),
                        true,
                        None,
                    ),
                ],
                non_authorities: vec![],
            }
        }

        fn invoke(
            &self,
            operation: &Operation,
            inputs: &BTreeMap<String, TypedValue>,
        ) -> OperationResult {
            let value = match operation.id.as_str() {
                "arithmetic.add" => {
                    inputs["a"].value.as_f64().unwrap() + inputs["b"].value.as_f64().unwrap()
                }
                "arithmetic.scale" => {
                    inputs["value"].value.as_f64().unwrap()
                        * inputs["factor"].value.as_f64().unwrap()
                }
                _ => f64::NAN,
            };
            operation_result_ready(operation, json!(value), inputs)
        }
    }

    fn catalog() -> Catalog {
        let mut catalog = Catalog::new();
        catalog.register(Arithmetic);
        catalog
    }

    fn scalar(value: f64) -> TypedValue {
        TypedValue {
            schema: "atlas.value.scalar/1".into(),
            value: json!(value),
        }
    }

    fn node(
        id: &str,
        operation: &str,
        kind: &str,
        effect: &str,
        inputs: BTreeMap<String, String>,
        semantic_key: &str,
    ) -> SharedNode {
        SharedNode {
            id: id.into(),
            operation: operation.into(),
            kind: kind.into(),
            effect: effect.into(),
            inputs,
            semantic_key: semantic_key.into(),
            semantic: None,
            output_schema: "atlas.value.scalar/1".into(),
        }
    }

    fn plan(nodes: Vec<SharedNode>, roots: &[&str]) -> SharedPlan {
        SharedPlan {
            schema: SCHEMA_SHARED_PLAN.into(),
            id: "worker-bridge-test".into(),
            globals: BTreeMap::from([
                ("a".into(), scalar(2.0)),
                ("b".into(), scalar(3.0)),
                ("f".into(), scalar(4.0)),
            ]),
            nodes,
            derivations: Vec::new(),
            roots: roots.iter().map(|root| (*root).to_string()).collect(),
        }
    }

    fn sum_plan() -> SharedPlan {
        plan(
            vec![node(
                "sum",
                "arithmetic.add",
                NODE_KIND_CATALOG,
                "read",
                BTreeMap::from([
                    ("a".into(), "global:a".into()),
                    ("b".into(), "global:b".into()),
                ]),
                "",
            )],
            &["sum"],
        )
    }

    fn mixed_plan() -> SharedPlan {
        plan(
            vec![
                node(
                    "sum",
                    "arithmetic.add",
                    NODE_KIND_CATALOG,
                    "read",
                    BTreeMap::from([
                        ("a".into(), "global:a".into()),
                        ("b".into(), "global:b".into()),
                    ]),
                    "",
                ),
                node(
                    "worker",
                    "worker.multiply",
                    NODE_KIND_WORKER,
                    "read",
                    BTreeMap::from([
                        ("value".into(), "cell:sum".into()),
                        ("factor".into(), "global:f".into()),
                    ]),
                    "",
                ),
            ],
            &["sum", "worker"],
        )
    }

    #[test]
    fn catalog_plan_is_identical_with_and_without_bridge() {
        let catalog = catalog();
        let plan = sum_plan();
        let without = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
        let calls = AtomicUsize::new(0);
        let bridge_fn = |_call: &WorkerCall| -> Result<TypedValue, String> {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(scalar(0.0))
        };
        let bridge = &bridge_fn;
        let with = run_shared_plan_with_worker_bridge(
            &catalog,
            None,
            &plan,
            &plan.roots,
            None,
            None,
            None,
            Some(bridge),
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(without, with);
        assert!(with.complete);
        assert_eq!(with.steps["sum"].status, "ready");
        assert_eq!(with.steps["sum"].output.as_ref().unwrap().value, json!(5.0));
    }

    #[test]
    fn worker_node_without_bridge_is_blocked_and_leaves_catalog_steps_untouched() {
        let catalog = catalog();
        let plan = mixed_plan();
        let result = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
        assert!(!result.complete);
        assert_eq!(result.steps["sum"].status, "ready");
        assert_eq!(
            result.steps["sum"].output.as_ref().unwrap().value,
            json!(5.0)
        );
        let worker = &result.steps["worker"];
        assert_eq!(worker.status, "blocked");
        assert!(worker.output.is_none());
        let reason = worker.reason.as_ref().unwrap();
        assert!(reason.contains("缺少 bridge"), "{reason}");

        let catalog_only =
            run_shared_plan(&catalog, None, &sum_plan(), &["sum".to_string()], None).unwrap();
        assert_eq!(result.steps["sum"], catalog_only.steps["sum"]);
    }

    #[test]
    fn worker_node_with_bridge_is_ready_and_records_provenance() {
        let catalog = catalog();
        let plan = mixed_plan();
        let calls = AtomicUsize::new(0);
        let bridge_fn = |call: &WorkerCall| -> Result<TypedValue, String> {
            calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(call.op, "worker.multiply");
            let value = call.inputs["value"].value.as_f64().unwrap()
                * call.inputs["factor"].value.as_f64().unwrap();
            Ok(scalar(value))
        };
        let bridge = &bridge_fn;
        let result = run_shared_plan_with_worker_bridge(
            &catalog,
            None,
            &plan,
            &plan.roots,
            None,
            None,
            None,
            Some(bridge),
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(result.complete);
        let worker = &result.steps["worker"];
        assert_eq!(worker.status, "ready");
        assert_eq!(worker.output.as_ref().unwrap().value, json!(20.0));
        assert!(worker.key.is_none(), "worker 节点默认不进语义缓存");
        let provenance = worker.provenance.as_ref().expect("provenance");
        assert!(provenance.is_object());
        assert_eq!(provenance["op"], json!("worker.multiply"));
        assert!(provenance["bridge"].is_string());
    }

    #[test]
    fn node_violations_name_kind_and_worker_read_constraints() {
        let valid = node(
            "n",
            "worker.op",
            NODE_KIND_WORKER,
            "read",
            BTreeMap::new(),
            "",
        );
        assert!(valid.node_violations().is_empty());

        let bad_kind = node("n", "worker.op", "action", "read", BTreeMap::new(), "");
        assert!(bad_kind
            .node_violations()
            .iter()
            .any(|violation| violation.contains("kind")));

        let bad_effect = node(
            "n",
            "worker.op",
            NODE_KIND_WORKER,
            "write",
            BTreeMap::new(),
            "",
        );
        assert!(bad_effect
            .node_violations()
            .iter()
            .any(|violation| violation.contains("effect") && violation.contains("只读纯性")));

        let empty_id = node(
            " ",
            "worker.op",
            NODE_KIND_CATALOG,
            "read",
            BTreeMap::new(),
            "",
        );
        assert!(empty_id
            .node_violations()
            .iter()
            .any(|violation| violation.contains("id")));

        let empty_operation = node("n", " ", NODE_KIND_CATALOG, "read", BTreeMap::new(), "");
        assert!(empty_operation
            .node_violations()
            .iter()
            .any(|violation| violation.contains("operation")));
    }

    #[test]
    fn legacy_plan_json_without_kind_parses_as_catalog_and_keeps_behavior() {
        let legacy: SharedPlan = serde_json::from_value(json!({
            "schema": SCHEMA_SHARED_PLAN,
            "id": "legacy",
            "globals": {
                "a": {"schema": "atlas.value.scalar/1", "value": 2.0},
                "b": {"schema": "atlas.value.scalar/1", "value": 3.0}
            },
            "nodes": [{
                "id": "sum",
                "operation": "arithmetic.add",
                "effect": "read",
                "inputs": {"a": "global:a", "b": "global:b"},
                "semantic_key": "",
                "output_schema": "atlas.value.scalar/1"
            }],
            "roots": ["sum"]
        }))
        .unwrap();
        assert_eq!(legacy.nodes[0].kind, NODE_KIND_CATALOG);
        assert!(legacy.nodes[0].node_violations().is_empty());

        let catalog = catalog();
        let plain = run_shared_plan(&catalog, None, &legacy, &legacy.roots, None).unwrap();
        let bridge_fn = |_call: &WorkerCall| -> Result<TypedValue, String> { Ok(scalar(0.0)) };
        let bridge = &bridge_fn;
        let with_bridge = run_shared_plan_with_worker_bridge(
            &catalog,
            None,
            &legacy,
            &legacy.roots,
            None,
            None,
            None,
            Some(bridge),
        )
        .unwrap();
        assert_eq!(plain, with_bridge);
        assert!(plain.complete);
        assert_eq!(plain.steps["sum"].status, "ready");
        assert_eq!(
            plain.steps["sum"].output.as_ref().unwrap().value,
            json!(5.0)
        );
    }
}
