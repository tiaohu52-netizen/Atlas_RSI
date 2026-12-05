//! 多份共享计划合并成一张需求图：同源单元折叠、roots 取并集、冲突即拒。

use super::*;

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

