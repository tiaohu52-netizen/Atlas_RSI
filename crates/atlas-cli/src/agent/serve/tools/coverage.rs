//! Compare the live dispatcher with the actual planner and runtime inventories.

use crate::agent::task::runtime;
use crate::capability::worker_inventory as worker_discovery;
use crate::{backend, formula, Args, Fault};
use atlas_assembly::Catalog;
use serde_json::{json, Value};
use std::collections::BTreeSet;

use crate::agent::task::worker_step;

pub(super) fn inventory(catalog: &Catalog) -> Result<Value, Fault> {
    let declared = catalog.operations();
    let ids: BTreeSet<_> = declared.iter().map(|op| op.id.clone()).collect();
    let components: BTreeSet<_> = declared.iter().map(|op| op.component.as_str()).collect();
    let eligible: BTreeSet<_> = atlas_assembly::cooperate::eligible_operations(catalog)
        .map_err(runtime)?
        .into_iter()
        .collect();
    let explicit_only: Vec<_> = ids.difference(&eligible).collect();
    let variants: Vec<_> = declared
        .iter()
        .flat_map(|op| {
            catalog
                .variants(&op.id)
                .into_iter()
                .map(|name| json!({"operation":op.id,"variant":name}))
        })
        .collect();
    let routes: Value = serde_json::from_str(worker_step::ROUTES).map_err(runtime)?;
    let native_groups: Vec<_> = routes["routes"].as_object().into_iter().flat_map(|o| o.keys())
        .filter(|g| worker_step::native_group(g).is_ok()).collect();
    let signatures = formula::signatures();
    let schemas = schema_inventory(&declared);
    let gap = gap_closure_summary(&schemas, explicit_only.len());
    let worker = worker_inventory();
    let backends = backend_inventory();
    let summary = json!({
        "components": catalog.components().len(),
        "catalog_operations": declared.len(),
        "planner_eligible": eligible.len(),
        "explicit_only_operations": explicit_only.len(),
        "formulas": signatures.len(),
        "registered_schemas": schemas["registered_count"],
        "worker_status": worker["status"],
        "worker_operations": worker["operation_count"],
        "worker_specimen_operations": worker["specimen_operations"].as_array().map_or(0, Vec::len),
        "cli_groups": routes["routes"].as_object().map_or(0, serde_json::Map::len),
        "cli_native_step_groups": native_groups.len(),
        "backends": backends["count"],
    });
    Ok(json!({
        "summary": summary,
        "catalog": {
            "components":components, "component_count":catalog.components().len(),
            "operations":ids, "operation_count":declared.len(),"variants":variants,
            "explicit_entry":"atlas_invoke or a saved invoke step",
            "scope":"registered contracts; individual results depend on inputs, availability and the selected store"
        },
        "planner":{
            "eligible":eligible, "eligible_count":eligible.len(), "explicit_only":explicit_only,
            "scope":"eligible producers before request-specific removals; a route also needs matching input types, target types and search budgets"
        },
        "formulas":{
            "signatures":signatures,"count":signatures.len(),"entry":"compute.evaluate",
            "scope":"compiled built-in formulas; local formula sources belong to their computation document"
        },
        "schemas":schemas,
        "worker":worker,
        "backends":backends,
        "cli":{
            "groups":routes["routes"],
            "native_step_groups":native_groups,
            "native_step_entry":"atlas_task explicit step kind=native with group and args",
            "dedicated_groups":{"agent":"atlas_task","worker":"worker steps and atlas_live","workspace":"host and native desktop lifecycle"},
            "scope":"native dispatch groups and their documented Agent access; file-oriented CLI options are not themselves typed planning nodes"
        },
        "external":{"executors":"caller-owned","producers":"caller-owned"},
        "gap_closure_summary":gap
    }))
}

fn schema_inventory(operations: &[atlas_assembly::Operation]) -> Value {
    let inputs: BTreeSet<_> = operations
        .iter()
        .flat_map(|op| op.inputs.iter().map(|port| port.schema.as_str()))
        .collect();
    let outputs: BTreeSet<_> = operations
        .iter()
        .map(|op| op.output.schema.as_str())
        .collect();
    let entries = atlas_registry::entries();
    let mut input_only = Vec::new();
    let mut output_only = Vec::new();
    let mut both = Vec::new();
    let mut no_port = Vec::new();
    for entry in entries {
        let group = match (
            inputs.contains(entry.schema_id),
            outputs.contains(entry.schema_id),
        ) {
            (true, true) => &mut both,
            (true, false) => &mut input_only,
            (false, true) => &mut output_only,
            (false, false) => &mut no_port,
        };
        group.push(entry.schema_id);
    }
    json!({"entry":"atlas_schema","registered_count":entries.len(),"input_only":input_only,
        "output_only":output_only,"input_and_output":both,"no_assembly_port":no_port,
        "scope":"registered schema IDs against declared assembly ports; a schema may be a nested type, a terminal artifact or a caller-provided input"})
}

/// 汇总债务与提案规划可直接消费的覆盖缺口计数。
fn gap_closure_summary(schemas: &Value, explicit_only_operations: usize) -> Value {
    let count = |key: &str| schemas[key].as_array().map_or(0, Vec::len);
    json!({
        "explicit_only_operations":explicit_only_operations,
        "no_assembly_port_schemas":count("no_assembly_port"),
        "input_only_schemas":count("input_only"),
        "output_only_schemas":count("output_only"),
        "input_and_output_schemas":count("input_and_output"),
        "scope":"counts derived from the same planner and schema inventories above; debt and proposal planners consume these gaps directly"
    })
}

/// 把 Worker 元数据按名称稳定排序后，压成每个操作一条的契约摘要。
fn summarize_worker_contracts(metadata: &[worker_discovery::WorkerMetadata]) -> Vec<Value> {
    let mut sorted: Vec<_> = metadata.iter().collect();
    sorted.sort_by(|left, right| left.name.cmp(&right.name));
    sorted
        .into_iter()
        .map(|entry| {
            json!({
                "operation":entry.name,
                "module":entry.module,
                "effect":entry.effect,
                "inputs":entry.ports.as_ref().map(|ports| json!(ports.inputs)),
                "output":entry.ports.as_ref().and_then(|ports| ports.output.clone()),
                "goals":entry.goals,
                "evidence_check":entry.evidence_check,
                "blocked":entry.blocked
            })
        })
        .collect()
}

/// 从契约摘要中筛出名称以 `specimen_` 开头的符号标本操作。
fn specimen_operations(contracts: &[Value]) -> Vec<Value> {
    contracts
        .iter()
        .filter(|contract| {
            contract["operation"]
                .as_str()
                .is_some_and(|name| name.starts_with("specimen_"))
        })
        .cloned()
        .collect()
}

/// 对比一次性操作清单与非 live 索引声明，给出两侧的差集。
fn index_parity(operations: &[Value], metadata: &[worker_discovery::WorkerMetadata]) -> Value {
    let dispatched: BTreeSet<&str> = operations
        .iter()
        .filter_map(Value::as_str)
        .filter(|name| *name != "live")
        .collect();
    let declared: BTreeSet<&str> = metadata
        .iter()
        .map(|entry| entry.name.as_str())
        .filter(|name| *name != "live")
        .collect();
    let missing_from_index: Vec<_> = dispatched.difference(&declared).copied().collect();
    let extra_in_index: Vec<_> = declared.difference(&dispatched).copied().collect();
    json!({
        "missing_from_index":missing_from_index,
        "extra_in_index":extra_in_index,
        "scope":"one_shot_operations names against non-live operation_index declarations; missing entries lack an index declaration, extra entries are not exposed as one-shot operations"
    })
}

fn worker_inventory() -> Value {
    let result = (|| -> Result<Value, Fault> {
        let args = Args::parse(&[], &[])?;
        let done = worker_discovery::load(&args)?;
        let operations = done["operations"].as_array().ok_or_else(|| {
            Fault::Runtime("当前 Worker 没有返回 inventory 控制回执".into())
        })?;
        if !operations.iter().all(Value::is_string) {
            return Err(Fault::Runtime("Worker 返回了无效的操作清单".into()));
        }
        let one_shot: Vec<_> = operations
            .iter()
            .filter(|op| op.as_str() != Some("live"))
            .collect();
        Ok(json!({"status":"observed","operations":operations,"operation_count":operations.len(),
            "one_shot_operations":one_shot,"one_shot_entry":"atlas_task step kind=worker",
            "resident_entry":"atlas_live or a saved live step", "input_bindings":"typed component or Worker output",
            "typed_outputs":"declare output_schema; Worker must return matching done.output",
            "model_commands":done["model_commands"],
            "scope":"runtime discovery only; model, inputs and device still required for model operations"}))
        .map(|mut worker| {
            // 仅当运行时返回 operation_index 时才追加契约摘要，缺失时保持原有观察结果不变。
            if done.get("operation_index").is_some() {
                // 索引格式异常时只跳过扩展字段，不把已成功的观察降级为 needs_backend。
                if let Ok(metadata) = worker_discovery::WorkerMetadata::from_index(&done) {
                    let contracts = summarize_worker_contracts(&metadata);
                    if let Some(object) = worker.as_object_mut() {
                        object.insert("contracts".into(), json!(contracts));
                        object.insert(
                            "specimen_operations".into(),
                            json!(specimen_operations(&contracts)),
                        );
                        object.insert("index_parity".into(), index_parity(operations, &metadata));
                    }
                }
            }
            worker
        })
    })();
    result.unwrap_or_else(
        |err| json!({"status":"needs_backend","operations":null,"reason":err.to_string()}),
    )
}

fn backend_inventory() -> Value {
    let result = (|| -> Result<Value, Fault> {
        let Some(path) = backend::read_registry_dir(None)? else {
            return Ok(json!({"status":"missing","manifests":null,"reason":"未配置后端声明目录"}));
        };
        let registry = atlas_backend::BackendRegistry::load_dir(&path).map_err(runtime)?;
        let entries: Vec<_> = registry
            .entries()
            .iter()
            .map(|entry| {
                json!({
                    "id":entry.manifest.id,"available_declared":entry.manifest.available,
                    "transport":entry.manifest.transport.kind.as_str()
                })
            })
            .collect();
        Ok(json!({"status":"declared","manifests":entries,"directory":path,"count":entries.len()}))
    })();
    result.unwrap_or_else(
        |err| json!({"status":"needs_backend","manifests":null,"reason":err.to_string()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_index() -> Value {
        json!({"operation_index":[
            {"id":"specimen_scan","status":"ready","readout":false,"reset":false,"synthetic":true,
             "extensions":{"worker":{"operation":"specimen_scan","module":"specimen","effect":"read_only",
                "ports":{"inputs":{"target":{"schema":"atlas.artifact_ref/1","required":true}},
                         "output":"atlas.measurement/1"},
                "goals":["observe"],"evidence_check":"present"}}},
            {"id":"analyze","status":"ready","readout":false,"reset":false,"synthetic":false,
             "extensions":{"worker":{"operation":"analyze","module":"core","effect":"compute",
                "ports":{"inputs":{},"output":"atlas.report/1"},"blocked":"needs model"}}}
        ]})
    }

    #[test]
    fn summarize_contracts_is_sorted_and_flags_specimens() {
        let done = synthetic_index();
        let metadata = worker_discovery::WorkerMetadata::from_index(&done)
            .expect("synthetic index must parse");
        let contracts = summarize_worker_contracts(&metadata);
        assert_eq!(contracts.len(), 2);
        assert_eq!(contracts[0]["operation"], "analyze");
        assert_eq!(contracts[0]["blocked"], "needs model");
        assert_eq!(contracts[1]["operation"], "specimen_scan");
        assert_eq!(contracts[1]["module"], "specimen");
        assert_eq!(contracts[1]["output"], "atlas.measurement/1");
        assert_eq!(contracts[1]["goals"], json!(["observe"]));
        assert_eq!(contracts[1]["evidence_check"], "present");
        let specimens = specimen_operations(&contracts);
        assert_eq!(specimens.len(), 1);
        assert_eq!(specimens[0]["operation"], "specimen_scan");
    }

    #[test]
    fn index_parity_reports_both_directions_without_live() {
        let done = synthetic_index();
        let metadata = worker_discovery::WorkerMetadata::from_index(&done)
            .expect("synthetic index must parse");
        let operations = json!(["analyze", "specimen_scan", "live", "stale"]);
        let parity = index_parity(operations.as_array().unwrap(), &metadata);
        assert_eq!(parity["missing_from_index"], json!(["stale"]));
        assert_eq!(parity["extra_in_index"], json!([]));
    }

    #[test]
    fn gap_summary_counts_synthetic_schema_inventory() {
        let schemas = json!({
            "input_only":["a"],
            "output_only":["b","c"],
            "input_and_output":["d"],
            "no_assembly_port":["e","f","g"]
        });
        let gap = gap_closure_summary(&schemas, 5);
        assert_eq!(gap["explicit_only_operations"], 5);
        assert_eq!(gap["no_assembly_port_schemas"], 3);
        assert_eq!(gap["input_only_schemas"], 1);
        assert_eq!(gap["output_only_schemas"], 2);
        assert_eq!(gap["input_and_output_schemas"], 1);
    }
}
