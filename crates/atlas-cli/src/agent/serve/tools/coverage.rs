//! Compare the live dispatcher with the actual planner and runtime inventories.

use crate::agent::task::runtime;
use crate::capability::worker_inventory as worker_discovery;
use crate::{backend, formula, Args, Fault};
use atlas_assembly::Catalog;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

use crate::agent::task::worker_step;

pub(super) fn inventory(catalog: &Catalog) -> Result<Value, Fault> {
    let routes: Value = serde_json::from_str(worker_step::ROUTES).map_err(runtime)?;
    report(catalog, worker_inventory(), routes)
}

/// 目录本身读不出来时（例如 worker 登记失败）：catalog / planner 段显式不可读，
/// worker 与后端仍按各自的独立探测报告。四个总计字段给 null 并写明原因——
/// 不折成空目录，也不折成缩小的数字。
pub(super) fn unavailable(reason: &str) -> Result<Value, Fault> {
    let routes: Value = serde_json::from_str(worker_step::ROUTES).map_err(runtime)?;
    let worker = worker_inventory();
    let backends = backend_inventory();
    let signatures = formula::signatures();
    let groups = routes["routes"].as_object();
    let native_groups: Vec<_> = groups
        .into_iter()
        .flat_map(|items| items.keys())
        .filter(|group| worker_step::native_group(group).is_ok())
        .collect();
    let missing = || json!({"status": "unavailable", "reason": reason});
    Ok(json!({
        "summary": {
            "components": Value::Null,
            "catalog_operations": Value::Null,
            "planner_eligible": Value::Null,
            "explicit_only_operations": Value::Null,
            "formulas": signatures.len(),
            "registered_schemas": Value::Null,
            "worker_status": worker["status"],
            "worker_operations": worker["operation_count"],
            "worker_specimen_operations": Value::Null,
            "cli_groups": groups.map_or(Value::Null, |items| json!(items.len())),
            "cli_native_step_groups": groups.map_or(Value::Null, |_| json!(native_groups.len())),
            "cli_scope": cli_scope(&routes),
            "backends": backends["count"],
            "count_scope": json!({
                "fields": TOTAL_FIELDS,
                "covers": Value::Null,
                "excludes": Value::Null,
                "reason": format!("{reason}：目录不可读，四个总计字段给 null 而不是缩小的数字"),
            }),
        },
        "catalog": {
            "components": Value::Null, "component_count": Value::Null,
            "worker_mounted": Value::Null, "operations": Value::Null,
            "operation_count": Value::Null, "variants": Value::Null,
            "worker_operations": Value::Null, "catalog_status": missing(),
        },
        "planner": {
            "eligible": Value::Null, "eligible_count": Value::Null,
            "explicit_only": Value::Null, "catalog_status": missing(),
        },
        "formulas": {"signatures":signatures,"count":signatures.len(),"entry":"compute.evaluate"},
        "schemas": {"status": "unavailable", "reason": reason},
        "worker": worker,
        "backends": backends,
        "cli": {"groups": routes["routes"], "native_step_groups": native_groups},
        "external": {"executors":"caller-owned","producers":"caller-owned"},
        "gap_closure_summary": Value::Null,
    }))
}

/// 把目录与 worker 的观察结果汇总成一份报告。
///
/// `worker` 由调用方传入：缺失态的计数口径要能在测试里确定地复现，不该取决于
/// 这台机器上有没有 `python3`。`routes` 同理：路由表里没有 `routes` 映射时
/// cli 段的组数必须是 null，这条也要能在测试里复现。
fn report(catalog: &Catalog, worker: Value, routes: Value) -> Result<Value, Fault> {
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
    let native_groups: Vec<_> = routes["routes"].as_object().into_iter().flat_map(|o| o.keys())
        .filter(|g| worker_step::native_group(g).is_ok()).collect();
    let signatures = formula::signatures();
    let schemas = schema_inventory(&declared);
    let gap = gap_closure_summary(&schemas, explicit_only.len());
    let worker_operations = worker_catalog_entries(&declared, &worker);
    let backends = backend_inventory();
    // 总计口径：worker.* 操作是否真的登记进了这份目录，worker 自身是否可观察。
    // 缺任一条时，`catalog_operations` / `components` / `planner_eligible` /
    // `explicit_only_operations` 只是 native 子集的计数；把它挂在总数名下，
    // 等于把「缺失」折叠进数字（ATLAS「缺失不折叠」不变量）。
    let scope = count_scope(&declared, &worker);
    let summary = json!({
        "components": scope.total(catalog.components().len()),
        "catalog_operations": scope.total(declared.len()),
        "planner_eligible": scope.total(eligible.len()),
        "explicit_only_operations": scope.total(explicit_only.len()),
        "formulas": signatures.len(),
        "registered_schemas": schemas["registered_count"],
        "worker_status": worker["status"],
        "worker_operations": worker["operation_count"],
        // 没看见 worker 时标本计数同样是缺失，不得折成 0。
        "worker_specimen_operations": worker["specimen_operations"]
            .as_array()
            .map_or(Value::Null, |items| json!(items.len())),
        // 路由表缺 `routes` 映射时组数无法计数：给 null，并在 cli_scope 里写明缺失。
        "cli_groups": routes["routes"]
            .as_object()
            .map_or(Value::Null, |groups| json!(groups.len())),
        "cli_native_step_groups": routes["routes"]
            .as_object()
            .map_or(Value::Null, |_| json!(native_groups.len())),
        "cli_scope": cli_scope(&routes),
        "backends": backends["count"],
        "count_scope": scope.declared,
    });
    Ok(json!({
        "summary": summary,
        "catalog": {
            "components":components, "component_count":catalog.components().len(),
            // 这份目录是不是真的含 worker.* 操作：枚举段的数字属于这份目录，
            // 不属于「Atlas 的全部操作」，读者要能一眼分开这两件事。
            "worker_mounted":scope.mounted,
            "operations":ids, "operation_count":declared.len(),"variants":variants,
            "worker_operations":worker_operations,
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

/// 四个总计字段的口径。
struct Scope {
    /// 四个总计字段是否可以当总数读。
    complete: bool,
    /// 这份目录里是否真的登记了 `worker.*` 操作。
    mounted: bool,
    /// 发布给调用方的口径说明。
    declared: Value,
}

/// 四个总计字段的名字；缺失时必须原样列出来，读者才知道哪几个数字不见了。
const TOTAL_FIELDS: [&str; 4] = [
    "components",
    "catalog_operations",
    "planner_eligible",
    "explicit_only_operations",
];

impl Scope {
    /// 总数可读时给数字，否则给 null——缺失就是缺失，不给缩小的数字。
    fn total(&self, count: usize) -> Value {
        if self.complete {
            json!(count)
        } else {
            Value::Null
        }
    }
}

/// 由目录本身与 worker 观察结果判定总计口径。
///
/// 判据只看两件可核对的事实：这份目录里有没有 `worker` 组件的操作，worker 自己
/// 是不是被观察到了。两者都不是「计数」本身，所以不会出现「用计数证明计数完整」。
fn count_scope(operations: &[atlas_assembly::Operation], worker: &Value) -> Scope {
    let mounted = operations.iter().any(|op| op.component == "worker");
    let observed = worker["status"].as_str() == Some("observed");
    let complete = mounted && observed;
    let declared = if complete {
        json!({
            "fields": TOTAL_FIELDS,
            "covers": ["native", "worker"],
            "excludes": [],
            "reason": Value::Null,
        })
    } else {
        let why = match worker.get("reason").and_then(Value::as_str) {
            Some(reason) => format!("worker 不可用（{reason}）"),
            None => "worker 可达但这份目录没有登记任何 worker.* 操作".to_string(),
        };
        json!({
            "fields": TOTAL_FIELDS,
            "covers": ["native"],
            "excludes": ["worker"],
            "reason": format!(
                "{why}：这四个字段只覆盖 native，因此给 null 而不是缩小的数字；native 子集的数字看本报告的 catalog / planner 段"
            ),
        })
    };
    Scope { complete, mounted, declared }
}

/// cli 段两个组数的来源与缺失说法。
///
/// `routes` 映射缺席时组数无法计数：两个字段给 null，原因写在 `reason` 里，
/// 而不是给一个读作「0 个组」的数字。
fn cli_scope(routes: &Value) -> Value {
    let fields = ["cli_groups", "cli_native_step_groups"];
    match routes["routes"].as_object() {
        Some(groups) => json!({
            "fields": fields,
            "source": "worker_step::ROUTES",
            "group_count": groups.len(),
            "reason": Value::Null,
        }),
        None => json!({
            "fields": fields,
            "source": "worker_step::ROUTES",
            "group_count": Value::Null,
            "reason": "路由表里没有 routes 映射：cli 段的组数无法计数，这两个字段给 null 而不是 0",
        }),
    }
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
                "description":entry.description,
                "when_not":entry.when_not,
                "evidence_check":entry.evidence_check,
                "blocked":entry.blocked
            })
        })
        .collect()
}

/// 按目标短语给 worker 操作建检索索引。
///
/// 一个目标被多个操作共用时列进 `shared_goals`：同名目标会让检索结果歧义，必须
/// 显式暴露，而不是让调用方静默挑一个。`description` / `when_not` 是 Worker 自己
/// 声明的值；未声明时保持空缺，目录描述的回退由 catalog 侧完成。
fn goal_index(metadata: &[worker_discovery::WorkerMetadata]) -> Value {
    // 目标 → 声明该目标的操作
    let mut index: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in metadata {
        for goal in &entry.goals {
            index.entry(goal.clone()).or_default().push(entry.name.clone());
        }
    }
    let shared_goals: Vec<String> = index
        .iter()
        .filter(|(_, operations)| operations.len() > 1)
        .map(|(goal, _)| goal.clone())
        .collect();
    let operations: Vec<Value> = metadata
        .iter()
        .map(|entry| {
            json!({
                "operation":entry.name,
                "goals":entry.goals,
                "description":entry.description,
                "when_not":entry.when_not,
            })
        })
        .collect();
    json!({
        "operations":operations,
        "operation_count":operations.len(),
        "shared_goals":shared_goals,
        "scope":"worker 操作的检索用目标短语与边界；description/when_not 是声明值，未声明时目录描述回退到 goals"
    })
}

/// 清单层的 worker 操作条目：目录里的每个 `worker.*` 操作都带上 Worker 自己声明的
/// 目标短语与边界，调用方按目标检索 worker 操作在清单层就能看见，不必绕到顶层
/// worker 段。
fn worker_catalog_entries(operations: &[atlas_assembly::Operation], worker: &Value) -> Vec<Value> {
    let declared: Vec<(String, &Value)> = worker
        .get("goal_index")
        .and_then(|index| index.get("operations"))
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| {
                    let name = row.get("operation").and_then(Value::as_str)?;
                    Some((name.to_string(), row))
                })
                .collect()
        })
        .unwrap_or_default();
    operations
        .iter()
        .filter(|operation| operation.component == "worker")
        .map(|operation| {
            let suffix = operation.id.strip_prefix("worker.").unwrap_or(operation.id.as_str());
            // `worker.<op>` 与 `worker.<op>.<mode>`：目标短语属于 `<op>` 本身。
            let row = declared
                .iter()
                .filter(|(name, _)| {
                    suffix == name.as_str() || suffix.starts_with(&format!("{name}."))
                })
                .max_by_key(|(name, _)| name.len())
                .map(|(_, row)| *row);
            json!({
                "operation": operation.id,
                "worker_op": row.and_then(|row| row.get("operation")).cloned().unwrap_or(Value::Null),
                "goals": row.and_then(|row| row.get("goals")).cloned().unwrap_or(Value::Null),
                "description": row.and_then(|row| row.get("description")).cloned().unwrap_or(Value::Null),
                "when_not": row.and_then(|row| row.get("when_not")).cloned().unwrap_or(Value::Null),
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
        .and_then(|mut worker| {
            // 仅当运行时返回 operation_index 时才追加契约摘要，缺失时保持原有观察结果不变。
            if done.get("operation_index").is_some() {
                // 索引存在但解析失败是「读不出来」，不是「没有扩展字段」：整条观察
                // 降级为 needs_backend 并带上原因，不能继续声称 observed。
                let metadata = worker_discovery::WorkerMetadata::from_index(&done)
                    .map_err(|error| {
                        Fault::Runtime(format!("Worker operation_index 无法解析：{error}"))
                    })?;
                let contracts = summarize_worker_contracts(&metadata);
                if let Some(object) = worker.as_object_mut() {
                    object.insert("contracts".into(), json!(contracts));
                    object.insert(
                        "specimen_operations".into(),
                        json!(specimen_operations(&contracts)),
                    );
                    object.insert("index_parity".into(), index_parity(operations, &metadata));
                    object.insert("goal_index".into(), goal_index(&metadata));
                }
            }
            Ok(worker)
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
    use atlas_assembly::{SharedWorkerExecutor, WorkerOperationSpec};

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

    #[test]
    fn goal_index_publishes_goals_description_and_shared_goals() {
        let done = json!({"operation_index":[
            {"id":"scan","status":"ready","readout":false,"reset":false,"synthetic":true,
             "extensions":{"worker":{"operation":"scan","module":"specimen","effect":"read_only",
                "ports":{"inputs":{},"output":"atlas.measurement/1"},
                "goals":["observe","archive"],
                "description":"扫描标本并登记归档",
                "when_not":"要取归档内容时用 read"}}},
            {"id":"read","status":"ready","readout":false,"reset":false,"synthetic":false,
             "extensions":{"worker":{"operation":"read","module":"core","effect":"compute",
                "ports":{"inputs":{},"output":"atlas.report/1"},
                "goals":["archive"]}}}
        ]});
        let metadata = worker_discovery::WorkerMetadata::from_index(&done)
            .expect("synthetic index must parse");
        let index = goal_index(&metadata);
        assert_eq!(index["operation_count"], json!(2));
        // 一个目标被两个操作共用时必须显式列进 shared_goals，不能静默挑一个。
        assert_eq!(index["shared_goals"], json!(["archive"]));
        let operations = index["operations"].as_array().expect("operations must be a list");
        assert_eq!(operations.len(), 2);
        let scan = &operations[0];
        assert_eq!(scan["operation"], json!("scan"));
        assert_eq!(scan["goals"], json!(["observe","archive"]));
        assert_eq!(scan["description"], json!("扫描标本并登记归档"));
        assert_eq!(scan["when_not"], json!("要取归档内容时用 read"));
        let read = &operations[1];
        assert_eq!(read["operation"], json!("read"));
        // 未声明的描述与边界保持空缺：缺失不折叠，也不替 Worker 编造。
        assert_eq!(read["description"], Value::Null);
        assert_eq!(read["when_not"], Value::Null);
    }

    #[test]
    fn catalog_entries_publish_worker_goals_at_the_catalog_layer() {
        let worker = json!({"goal_index": {"operations": [
            {"operation": "scan", "goals": ["observe"], "description": "扫描标本",
             "when_not": "要取归档内容时用 read"}]}});
        let operations = vec![
            atlas_assembly::Operation {
                id: "worker.scan".into(),
                component: "worker".into(),
                version: "1".into(),
                inputs: Vec::new(),
                constraints: Vec::new(),
                output: atlas_assembly::Port {
                    name: "output".into(),
                    schema: "application/json".into(),
                    description: String::new(),
                    required: true,
                },
                deterministic: true,
                read_only: true,
                availability: atlas_assembly::Availability::Ready,
                missing: None,
            },
            atlas_assembly::Operation {
                id: "model.inspect".into(),
                component: "model".into(),
                version: "1".into(),
                inputs: Vec::new(),
                constraints: Vec::new(),
                output: atlas_assembly::Port {
                    name: "output".into(),
                    schema: "application/json".into(),
                    description: String::new(),
                    required: true,
                },
                deterministic: true,
                read_only: true,
                availability: atlas_assembly::Availability::Ready,
                missing: None,
            },
        ];
        let entries = worker_catalog_entries(&operations, &worker);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["operation"], "worker.scan");
        assert_eq!(entries[0]["worker_op"], "scan");
        assert_eq!(entries[0]["goals"], json!(["observe"]));
        assert_eq!(entries[0]["description"], "扫描标本");
        assert_eq!(entries[0]["when_not"], "要取归档内容时用 read");
    }
    fn worker_observed(operations: &[&str]) -> Value {
        json!({
            "status": "observed",
            "operations": operations,
            "operation_count": operations.len(),
        })
    }

    fn routes() -> Value {
        serde_json::from_str(worker_step::ROUTES).expect("command_routes.json 是 JSON")
    }

    fn sample_worker_spec() -> WorkerOperationSpec {
        WorkerOperationSpec {
            id: "worker.specimen_scan".into(),
            worker_op: "specimen_scan".into(),
            fixed_request: std::collections::BTreeMap::new(),
            inputs: Vec::new(),
            output_schema: "atlas.measurement/1".into(),
            description: "测试用 worker 操作".into(),
            read_only: true,
            deterministic: false,
            missing: None,
        }
    }

    /// 契约：worker 不可用时四个总计字段是 null，并显式写出被排除的来源。
    ///
    /// 撤掉 `count_scope` 的判定、把 native 子集的计数照旧发布，这条测试就会红。
    #[test]
    fn worker_unavailable_never_publishes_a_shrunk_total() {
        let catalog = Catalog::discover();
        let worker = json!({
            "status": "needs_backend",
            "operations": Value::Null,
            "reason": "起不来 worker（python3 .../python/atlas_worker.py）：No such file or directory (os error 2)",
        });
        let report = report(&catalog, worker, routes()).expect("coverage report");
        let summary = &report["summary"];
        for field in TOTAL_FIELDS {
            assert!(
                summary[field].is_null(),
                "{field} 在 worker 不可用时必须是 null（不得折成 native 子集的数字），实际是 {}",
                summary[field]
            );
        }
        assert_eq!(summary["worker_status"], json!("needs_backend"));
        assert!(summary["worker_operations"].is_null());
        assert!(
            summary["worker_specimen_operations"].is_null(),
            "缺失的标本计数不得折成 0，实际是 {}",
            summary["worker_specimen_operations"]
        );
        assert_eq!(summary["count_scope"]["excludes"], json!(["worker"]));
        assert_eq!(summary["count_scope"]["covers"], json!(["native"]));
        assert_eq!(summary["count_scope"]["fields"], json!(TOTAL_FIELDS));
        let reason = summary["count_scope"]["reason"].as_str().expect("reason");
        assert!(reason.contains("worker 不可用"), "{reason}");
        assert!(reason.contains("null"), "{reason}");
        assert_eq!(report["catalog"]["worker_mounted"], json!(false));
    }

    /// 契约：worker 已登记进目录时四个总计字段仍是数字，口径说明不带排除。
    #[test]
    fn a_mounted_worker_keeps_the_plain_totals() {
        let mut catalog = Catalog::discover();
        let executor: SharedWorkerExecutor =
            std::sync::Arc::new(|_| Err("测试替身不真的调用 worker".to_string()));
        catalog
            .register_worker_operations(vec![sample_worker_spec()], executor)
            .expect("登记测试用 worker 操作");
        let report = report(&catalog, worker_observed(&["specimen_scan"]), routes())
            .expect("coverage report");
        let summary = &report["summary"];
        for field in TOTAL_FIELDS {
            assert!(
                summary[field].as_u64().is_some(),
                "{field} 在 worker 已登记时必须是数字，实际是 {}",
                summary[field]
            );
        }
        assert_eq!(
            summary["catalog_operations"].as_u64(),
            report["catalog"]["operation_count"].as_u64()
        );
        assert_eq!(summary["count_scope"]["excludes"], json!([]));
        assert_eq!(summary["count_scope"]["covers"], json!(["native", "worker"]));
        assert_eq!(report["catalog"]["worker_mounted"], json!(true));
        assert_eq!(summary["worker_operations"], json!(1));
    }

    /// 契约：路由表没有 `routes` 映射时，cli 段的两个组数是 null，并写明缺失原因。
    ///
    /// 把判定改回 `map_or(0, ...)`，这条测试就会红。
    #[test]
    fn a_missing_routes_map_never_publishes_zero_cli_groups() {
        let catalog = Catalog::discover();
        let report = report(&catalog, worker_observed(&["specimen_scan"]), json!({}))
            .expect("coverage report");
        let summary = &report["summary"];
        assert!(
            summary["cli_groups"].is_null(),
            "缺失的路由组数不得折成 0，实际是 {}",
            summary["cli_groups"]
        );
        assert!(
            summary["cli_native_step_groups"].is_null(),
            "同一张路由表缺失时 native 组数也不得折成 0，实际是 {}",
            summary["cli_native_step_groups"]
        );
        assert_eq!(
            summary["cli_scope"]["fields"],
            json!(["cli_groups", "cli_native_step_groups"])
        );
        let reason = summary["cli_scope"]["reason"].as_str().expect("reason");
        assert!(reason.contains("没有 routes 映射"), "{reason}");
    }

    /// 契约：路由表在册时 cli 段两个组数是数字，口径说明不留缺失原因。
    #[test]
    fn a_present_routes_map_keeps_cli_group_counts_numeric() {
        let catalog = Catalog::discover();
        let report = report(&catalog, worker_observed(&["specimen_scan"]), routes())
            .expect("coverage report");
        let summary = &report["summary"];
        assert!(
            summary["cli_groups"].as_u64().is_some(),
            "路由表在册时组数必须是数字，实际是 {}",
            summary["cli_groups"]
        );
        assert!(
            summary["cli_native_step_groups"].as_u64().is_some(),
            "路由表在册时 native 组数必须是数字，实际是 {}",
            summary["cli_native_step_groups"]
        );
        assert!(summary["cli_scope"]["reason"].is_null());
    }
}

