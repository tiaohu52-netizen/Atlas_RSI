//! 共享计划执行引擎：拓扑序推进、缓存命中、worker 桥调用与显式推导复用。

use super::*;
use super::resolution::{ordering, resolve_inputs, InputResolution};

/// Execute one plan, optionally replacing declared globals with values read
/// from an audited cache entry. Nested derivation runs pass `false` so a
/// derivation cannot recursively consume another derivation's cache key.
pub(super) fn run_plan_internal(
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
pub(super) fn run_plan_internal_with_bridge(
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

