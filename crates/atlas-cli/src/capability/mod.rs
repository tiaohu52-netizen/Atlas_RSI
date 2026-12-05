//! Capability graph: what the current catalog, registry and rules can produce,
//! consume and validate. This is discovery over existing declarations; it does
//! not execute a model or invent a question whitelist.

mod archive;
mod cooperate;
mod doctor;
mod graph;
mod inventory;
mod run;
pub(crate) mod scope;
mod surface;
pub(crate) mod worker_inventory;

use crate::{Args, Fault};
use atlas_assembly::Catalog;
use atlas_capability::{CapabilityPlan, OperationSpec};
pub(crate) use doctor::capability_checks;
use doctor::doctor_capabilities;
use graph::{
    build_graph, load_backends, normalize_schema_id, operation_schemas,
    report, routes_between,
};
use run::run_capability_plan;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;
use surface::{
    basis_capabilities, basis_cost_select_capabilities, closure_capabilities,
    collect_receipts_capabilities, crystallize_capabilities,
};

/// Port schemas that carry no registry contract **by design**.
///
/// `application/json` names a media type: the native and worker subprocess bridges carry a raw
/// JSON envelope, so the port names its media type instead of a typed contract. The list is
/// declared here once and read by both surfaces that judge port coverage, so the audit report and
/// the doctor cannot disagree about the same catalog.
pub(crate) const PORT_SCHEMA_EXCEPTIONS: &[&str] = &["application/json"];

const USAGE: &str = "\
atlas capability —— 能力图：由组件目录、契约注册表和检查规则推导

用法：
  atlas capability graph [--backends <目录>] [--json] [--out <文件>]
        列出已登记的组件、数据类型、操作和检查规则，以及它们之间的连接。
  atlas capability inventory [--kind <类别>] [--query <搜索词>] [--data <数据路径>] [--backends <目录>] [--adapters <文件>] [--out <文件>]
        从原生组件、Worker、公式、后端和本地数据目录发现能力；按类别或关键字查找。
  atlas capability artifacts <研究目录> [--work <根>] [--task <id>] [--file <相对路径>] [--schema <类型>] [--members] [--json]
        查找已有研究中的类型化值、成功步骤与 SHA-256 引用。按需检查内层数据，可从 derive.archives 继续计算。
  atlas capability explain <id> [--depth N] [--data <数据路径>] [--json]
        查找该声明的输入、产物、使用方和调用入口。--depth 按真实声明的类型边展开多跳。
  atlas capability prepare <id> [--request <调用者提供的 JSON>] [--write-request <文件>] [--out <文件>]
        生成可执行的参数数组、请求和缺项。保存到 --write-request 后，显式运行参数数组中的命令。
  atlas capability impact --remove <component> [--json]
        列出移除指定组件会影响的操作和数据类型。
  atlas capability route --from <schema> --to <schema> [--depth N] [--limit M] [--all] [--json]
        查找从输入类型到结果类型的最短操作路径。--depth 默认 8，--limit 默认 32，--all 不设上限。
  atlas capability plan --from <schema[,schema]> --to <schema> [--prefer <operation[,operation]>] [--session <session.json>] [--cache <文件>] [--cache-max-entries N] [--cache-max-bytes N] [--out <plan.json>]
        从所需结果向前查找每一步的输入，生成计算计划。--prefer 优先选择指定操作。
        --session 指出哪些输入可从会话中取得。--cache 保存计划，组件目录变更时重新规划。
        --cache-max-entries 和 --cache-max-bytes 限制缓存条目数及总字节数。
  atlas capability run --plan <plan.json> [--inputs <inputs.json>] [--session <session.json>] [--bindings <bindings.json>] [--cache <文件>] [--cache-max-entries N] [--conditions <k=v,k=v>] [--receipt <out.json>] [--out <run.json>]
        执行计划。优先使用 --inputs 提供的值，再按 --bindings 和会话查找其余输入。
        --bindings 的值形如 artifact:<id>[#/<pointer>]。--cache-max-entries 限制缓存条目数。
        --conditions 记录数据划分、随机种子等条件。--receipt 把计划、结果和条件存为一份执行记录。
  atlas capability run --discovery <discovery.json> --target <schema[,schema]> [--inputs <inputs.json>] [--session <session.json>] [--bindings <bindings.json>] [--cache <文件>] [--cache-max-entries N] [--out <run.json>]
        执行先前为指定目标找到的计划。共同的步骤只计算一次。
  atlas capability run --discovery <discovery.json> --all [--inputs <inputs.json>] [--session <session.json>] [--bindings <bindings.json>] [--cache <文件>] [--cache-max-entries N] [--out <run.json>]
        执行所有已经找到计划的目标。共同的步骤只计算一次。
  atlas capability discover [--from <schema[,schema]>] [--session <session.json>] [--prefer <operation[,operation]>] [--depth N] [--limit M] [--no-plans] [--summary] [--out <discovery.json>]
        从已有数据类型出发，按深度与数量上限列出能得到的结果。--session 可从会话中补充已有的类型。
  atlas capability cooperate <request.json> [--store <目录>] [--out <文件>]
        给出已有的值和所需结果的类型。mode=discover 查找路径，mode=evaluate 也执行计算。
        报告写明哪些输入缺失或哪些搜索达到上限。
  atlas capability closure [--available <schema[,schema]>] [--session <session.json>] [--depth N] [--max-nodes M] [--out <closure.json>]
        按给定深度和数量上限列出能从已有输入算出的结果类型。每种类型附一份计算计划。
        达到搜索上限的部分记录在 frontier。
  atlas capability crystallize --receipt <run.json[,run.json…]> --threshold N [--out <crystal.json>]
        从执行记录中挑出重复出现的路径，建议把它们保存成可复用组合。
        报告列出出现次数、执行条件和定义。采用时用 component define 检查定义，再放入 ATLAS_COMPOSITIONS。
  atlas capability crystallize --collection <collection.json> --threshold N [--out <crystal.json>]
        从 collect-receipts 收集的执行记录中查找重复路径。集合已包含每份完整记录。
  atlas capability collect-receipts (--receipt <run.json[,…]> | --dir <回执目录>) [--source-refs <ref,…>] [--plan-ids <id,…>] [--roots <root,…>] [--conditions <k=v,…>] [--out <collection.json>]
        检查、筛选执行记录，并按内容摘要去掉重复项。核对 store:<digest> 引用，报告拒绝的来源及原因。
  atlas capability basis [--candidates <L1 schema,…>] [--session <session.json>] --targets <schema,…> --exact-limit N [--out <basis.json>]
        选择一组原始测量，使给定的结果可以由它们推导。候选数超过 --exact-limit 时用贪心法。
        报告无法覆盖的目标及原因。
  atlas capability basis-cost-select [--candidates <L1 schema,…>] [--session <session.json>] --targets <schema,…> --exact-limit N --costs <costs.json> --objective <成本维> [--budgets <维=上限,…>] [--out <selection.json>]
        在预算内按 --objective 指定的成本指标选测量。缺成本时记为 unpriced。
        无法覆盖全部目标时列出仍可比较的方案。贪心求解时报告近似界 H(max_cover)。
  atlas capability audit [--json] [--out <audit.json>]
        统计当前目录的直接生产/消费连接、外部输入与终端输出，指出连通与孤立
  atlas capability doctor [--json] [--probe] [--out <doctor.json>]
        自检 catalog / registry / 端口覆盖 / plan / shared-plan run / 规则挂载，不调用模型或后端；
        目录计数默认只报 native 目录，worker.* 不探测（口径见 catalog_scope 的 covers / excludes / reason）；
        --probe 现场把 worker.* 挂到目录克隆上测一次，报 manifest 全量 = native + worker.*
";

pub fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(
        argv,
        &["json", "no-plans", "summary", "all", "members", "frames", "verify", "probe"],
    )?;
    match args.positional.first().map(String::as_str) {
        Some("graph") => {
            let (catalog, _) = crate::catalog::discover()?;
            let index = atlas_assembly::ComponentIndex::from_catalog(&catalog, None);
            let backends = load_backends(args.flag("backends"))?;
            let graph = build_graph(&index, &backends);
            report(&graph, args.flag("out").map(Path::new), args.switch("json"))
        }
        Some("inventory") => inventory::list(&args),
        Some("artifacts") => archive::artifacts(&args),
        Some("explain") => inventory::explain(&args),
        Some("prepare") => inventory::prepare(&args),
        Some("impact") => {
            let component = args
                .flag("remove")
                .ok_or_else(|| Fault::Usage("capability impact 需要 --remove <component>".into()))?;
            let (mut catalog, _) = crate::catalog::discover()?;
            let before = operation_schemas(&catalog);
            let removed = catalog.remove(component).ok_or_else(|| {
                Fault::Usage(format!("组件 `{component}` 不在当前 catalog"))
            })?;
            let after = operation_schemas(&catalog);
            let removed_ops: Vec<&String> = before
                .keys()
                .filter(|id| !after.contains_key(*id))
                .collect();
            let mut still_produced = BTreeSet::new();
            for (_, output) in after.values() {
                still_produced.insert(output.clone());
            }
            let mut lost_schemas = BTreeSet::new();
            for id in &removed_ops {
                if let Some((_, output)) = before.get(*id) {
                    if !still_produced.contains(output) {
                        lost_schemas.insert(output.clone());
                    }
                }
            }
            let mut orphaned_consumers = Vec::new();
            for (id, (inputs, _)) in &after {
                if inputs.iter().any(|input| lost_schemas.contains(input)) {
                    orphaned_consumers.push(id.clone());
                }
            }
            let value = json!({
                "removed_component": removed.id,
                "removed_operations": removed_ops,
                "lost_output_schemas": lost_schemas,
                "remaining_operations_with_lost_inputs": orphaned_consumers,
            });
            write_value(&value, args.flag("out").map(Path::new), args.switch("json"))
        }
        Some("route") => {
            let from = args
                .flag("from")
                .ok_or_else(|| Fault::Usage("capability route 需要 --from <schema>".into()))?;
            let to = args
                .flag("to")
                .ok_or_else(|| Fault::Usage("capability route 需要 --to <schema>".into()))?;
            let max_depth: usize = args
                .flag("depth")
                .map(|raw| raw.parse::<usize>().map_err(|_| Fault::Usage("--depth 必须是正整数".into())))
                .transpose()?
                .unwrap_or(8);
            let max_routes = if args.switch("all") {
                None
            } else {
                let limit: usize = args
                    .flag("limit")
                    .map(|raw| raw.parse::<usize>().map_err(|_| Fault::Usage("--limit 必须是正整数".into())))
                    .transpose()?
                    .unwrap_or(32);
                if limit == 0 {
                    return Err(Fault::Usage("--limit 必须 ≥ 1；不设上限请使用 --all".into()));
                }
                Some(limit)
            };
            if max_depth == 0 {
                return Err(Fault::Usage("--depth 必须 ≥ 1".into()));
            }
            let (catalog, _) = crate::catalog::discover()?;
            let index = atlas_assembly::ComponentIndex::from_catalog(&catalog, None);
            let backends = load_backends(args.flag("backends"))?;
            let graph = build_graph(&index, &backends);
            let from = normalize_schema_id(from);
            let to = normalize_schema_id(to);
            let routes = routes_between(&graph, &from, &to, max_depth, max_routes);
            let reachable = !routes.is_empty();
            let missing = if reachable {
                Value::Null
            } else {
                json!(format!(
                    "在 {max_depth} 步内没有从 `{from}` 消费并产出 `{to}` 的操作路径；检查输入契约、组件是否加载、增大 --depth，以及是否需要新增 operation"
                ))
            };
            let value = json!({
                "from": from,
                "to": to,
                "reachable": reachable,
                "routes": routes,
                "missing": missing,
            });
            write_value(&value, args.flag("out").map(Path::new), args.switch("json"))
        }
        Some("plan") => {
            let from = args.flag("from");
            let to = args
                .flag("to")
                .ok_or_else(|| Fault::Usage("capability plan 需要 --to <schema>".into()))?;
            let (catalog, approved) = crate::catalog::discover()?;
            let operations = operation_specs(&catalog)?;
            let have: Vec<&str> = from
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|schema| !schema.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            // T2-13 具名值：--named name=schema[,name=schema]。
            // 同 schema 的多个值按端口角色名或显式 port value 绑定；歧义具名拒绝。
            let mut named: Vec<atlas_capability::NamedValue> = Vec::new();
            if let Some(raw) = args.flag("named") {
                for pair in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                    let (name, schema) = pair.split_once('=').ok_or_else(|| {
                        Fault::Usage(format!("--named 需要 name=schema 形式，得到 `{pair}`"))
                    })?;
                    let name = name.trim();
                    let schema = schema.trim();
                    if name.is_empty() || schema.is_empty() {
                        return Err(Fault::Usage(format!(
                            "--named 的 name 与 schema 都不能为空：`{pair}`"
                        )));
                    }
                    if named.iter().any(|value| value.name == name) {
                        return Err(Fault::Usage(format!("--named 的值名 `{name}` 重复")));
                    }
                    named.push(atlas_capability::NamedValue {
                        name: name.to_string(),
                        schema: schema.to_string(),
                    });
                }
            }
            if have.is_empty() && named.is_empty() {
                return Err(Fault::Usage(
                    "capability plan 需要 --from <schema[,schema]> 或 --named <name=schema[,...]>".into(),
                ));
            }
            let preferred = preferred_operations(&catalog, &args)?;
            let cache_path = args.flag("cache").map(Path::new);
            let cache_max_entries = parse_cache_size(&args, "cache-max-entries", 1024)?;
            let cache_max_bytes = parse_cache_size(&args, "cache-max-bytes", 32 * 1024 * 1024)?;
            let mut cache = atlas_capability::PlanCache::load(
                cache_path,
                &atlas_capability::catalog_digest(&operations),
                cache_max_entries,
                cache_max_bytes,
            );
            let mut plan = if named.is_empty() {
                let bindings: Vec<String> =
                    have.iter().map(|schema| (*schema).to_string()).collect();
                cache.plan(&operations, to, &bindings, &preferred)
            } else {
                for schema in &have {
                    if named.iter().any(|value| value.name == *schema) {
                        return Err(Fault::Usage(format!(
                            "--from 的 `{schema}` 与 --named 的值名冲突"
                        )));
                    }
                    named.push(atlas_capability::NamedValue {
                        name: (*schema).to_string(),
                        schema: (*schema).to_string(),
                    });
                }
                cache.plan_named(&operations, to, &named, &preferred)
            };
            if let Some(path) = cache_path {
                cache.save(path).map_err(Fault::Runtime)?;
            }
            let errors = atlas_capability::plan_violations(&plan);
            if !errors.is_empty() {
                return Err(Fault::Runtime(format!(
                    "capability plan 不合约：{}",
                    errors.join("；")
                )));
            }
            if let Some(session) = run::load_session(&args)? {
                let annotation = session_annotation(&session, &plan);
                plan.meta.insert("session".into(), annotation);
            }
            plan.meta
                .insert("approved_compositions".into(), json!(approved));
            stamp_code_version(&mut plan.meta);
            let value = serde_json::to_value(&plan)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
            if plan.complete {
                Ok(())
            } else {
                let diagnostics = plan
                    .meta
                    .get("diagnostics")
                    .and_then(Value::as_object)
                    .map(|entries| {
                        entries
                            .iter()
                            .map(|(schema, reasons)| {
                                let reasons = reasons
                                    .as_array()
                                    .map(|items| {
                                        items
                                            .iter()
                                            .filter_map(Value::as_str)
                                            .collect::<Vec<_>>()
                                            .join("；")
                                    })
                                    .unwrap_or_default();
                                format!("{schema} ← {reasons}")
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                let mut message = format!(
                    "capability plan 缺输入：{}；计划已保留 missing，不补默认值",
                    plan.missing.join("、")
                );
                if !diagnostics.is_empty() {
                    message.push_str(&format!("；候选诊断：{diagnostics}"));
                }
                Err(Fault::Runtime(message))
            }
        }
        Some("run") => run_capability_plan(&args),
        Some("discover") => discover_capabilities(&args),
        Some("cooperate") => cooperate::run(&args),
        Some("closure") => closure_capabilities(&args),
        Some("crystallize") => crystallize_capabilities(&args),
        Some("collect-receipts") => collect_receipts_capabilities(&args),
        Some("basis") => basis_capabilities(&args),
        Some("basis-cost-select") => basis_cost_select_capabilities(&args),
        Some("audit") => audit_capabilities(&args),
        Some("doctor") => doctor_capabilities(&args),
        _ => Err(Fault::Usage(
            "capability inventory|artifacts|explain|prepare|graph|impact|route|plan|run|discover|cooperate|closure|crystallize|collect-receipts|basis|basis-cost-select|audit|doctor".into(),
        )),
    }
}

fn discover_capabilities(args: &Args) -> Result<(), Fault> {
    let mut seeds: BTreeSet<String> = BTreeSet::new();
    if let Some(from) = args.flag("from") {
        for schema in from
            .split(',')
            .map(str::trim)
            .filter(|schema| !schema.is_empty())
        {
            seeds.insert(schema.to_string());
        }
    }
    let session = run::load_session(args)?;
    let mut session_schemas = Vec::new();
    if let Some(session) = &session {
        let schemas = crate::measurement::session_input_schemas(session);
        if schemas.is_empty() {
            return Err(Fault::Runtime(format!(
                "session `{}` 没有 observed artifact，发现没有可用种子",
                session.id
            )));
        }
        session_schemas = schemas.iter().cloned().collect();
        seeds.extend(schemas);
    }
    if seeds.is_empty() {
        return Err(Fault::Usage(
            "capability discover 需要 --from <schema[,schema]> 和/或 --session <session.json>"
                .into(),
        ));
    }
    let have: Vec<&str> = seeds.iter().map(String::as_str).collect();
    let depth: usize = args
        .flag("depth")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| Fault::Usage("--depth 必须是正整数".into()))
        })
        .transpose()?
        .unwrap_or(3);
    let limit: usize = args
        .flag("limit")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| Fault::Usage("--limit 必须是正整数".into()))
        })
        .transpose()?
        .unwrap_or(1000);
    if depth == 0 || limit == 0 {
        return Err(Fault::Usage("--depth / --limit 必须 ≥ 1".into()));
    }
    let (catalog, approved) = crate::catalog::discover()?;
    let operations = operation_specs(&catalog)?;
    let preferred = preferred_operations(&catalog, args)?;
    let preferred_refs: Vec<&str> = preferred.iter().map(String::as_str).collect();
    let mut discovery = atlas_capability::discover_with_preferences(
        &operations,
        &have,
        depth,
        limit,
        !args.switch("no-plans") && !args.switch("summary"),
        !args.switch("summary"),
        &preferred_refs,
    );
    if let Some(session) = &session {
        discovery
            .meta
            .insert("source_session".into(), Value::from(session.id.clone()));
        discovery
            .meta
            .insert("session_schemas".into(), Value::from(session_schemas));
        for target in &mut discovery.targets {
            if let Some(plan) = &mut target.plan {
                let annotation = session_annotation(session, plan);
                plan.meta.insert("session".into(), annotation);
            }
        }
    }
    discovery
        .meta
        .insert("approved_compositions".into(), json!(approved));
    stamp_code_version(&mut discovery.meta);
    let value =
        serde_json::to_value(&discovery).map_err(|error| Fault::Runtime(error.to_string()))?;
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    if discovery.truncated {
        eprintln!(
            "capability discover 达到 limit={}；增加 --limit 或降低 --depth 才能继续",
            discovery.state_limit
        );
    }
    Ok(())
}

fn audit_capabilities(args: &Args) -> Result<(), Fault> {
    let (catalog, approved) = crate::catalog::discover()?;
    let operations = operation_specs(&catalog)?;
    let mut report = atlas_capability::audit(&operations);
    let mut known: BTreeSet<&str> = atlas_registry::entries()
        .iter()
        .map(|entry| entry.schema_id)
        .collect();
    for (_, schema_id) in atlas_registry::alias_ids() {
        known.insert(schema_id);
    }
    let mut ports: BTreeSet<String> = BTreeSet::new();
    for operation in catalog.operations() {
        ports.insert(operation.output.schema.clone());
        for input in &operation.inputs {
            ports.insert(input.schema.clone());
        }
    }
    let excepted: Vec<String> = ports
        .iter()
        .filter(|schema| PORT_SCHEMA_EXCEPTIONS.contains(&schema.as_str()))
        .cloned()
        .collect();
    let unregistered: Vec<String> = ports
        .iter()
        .filter(|schema| {
            !known.contains(schema.as_str()) && !PORT_SCHEMA_EXCEPTIONS.contains(&schema.as_str())
        })
        .cloned()
        .collect();
    report.meta.insert("port_schemas".into(), json!(ports.len()));
    report
        .meta
        .insert("registered_port_schemas".into(), json!(ports.len() - unregistered.len()));
    report
        .meta
        .insert("unregistered_port_schemas".into(), json!(unregistered));
    report.meta.insert("excepted_port_schemas".into(), json!(excepted));
    report.meta.insert(
        "unregistered_note".into(),
        json!("unregistered port schemas have no registry contract; register one or document the exception"),
    );
    report
        .meta
        .insert("approved_compositions".into(), json!(approved));
    stamp_code_version(&mut report.meta);
    let value = serde_json::to_value(&report).map_err(|error| Fault::Runtime(error.to_string()))?;
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))
}

pub(super) fn session_annotation(
    session: &atlas_session::measurement::MeasurementSession,
    plan: &CapabilityPlan,
) -> Value {
    let mut satisfied = Vec::new();
    let mut ambiguous = Vec::new();
    let mut unsatisfied = Vec::new();
    for input in &plan.inputs {
        let candidates =
            crate::measurement::session_input_candidates(session, &input.schema);
        match candidates.len() {
            0 => unsatisfied.push(input.name.clone()),
            1 => satisfied.push(input.name.clone()),
            _ => ambiguous.push(input.name.clone()),
        }
    }
    json!({
        "id": session.id,
        "satisfied": satisfied,
        "ambiguous": ambiguous,
        "unsatisfied": unsatisfied,
    })
}

pub(crate) fn operation_specs(catalog: &Catalog) -> Result<Vec<OperationSpec>, Fault> {
    atlas_assembly::cooperate::operation_specs(catalog).map_err(Fault::Runtime)
}

fn preferred_operations(catalog: &Catalog, args: &Args) -> Result<Vec<String>, Fault> {
    let mut preferred: Vec<String> = Vec::new();
    if let Some(list) = args.flag("prefer") {
        for id in list
            .split(',')
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            if preferred.iter().any(|item| item == id) {
                continue;
            }
            match catalog.operation(id) {
                Some(operation) if operation.read_only && operation.deterministic => {
                    preferred.push(id.to_string());
                }
                Some(_) => {
                    return Err(Fault::Usage(format!(
                        "--prefer 的 operation `{id}` 不是只读确定性操作"
                    )));
                }
                None => {
                    return Err(Fault::Usage(format!(
                        "--prefer 的 operation `{id}` 不在 Catalog"
                    )));
                }
            }
        }
    }
    Ok(preferred)
}

/// 解析 `--cache-max-entries` / `--cache-max-bytes`；0 不是「无上限」，是非法值。
fn parse_cache_size(args: &Args, flag: &str, default: usize) -> Result<usize, Fault> {
    let value = match args.flag(flag) {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| Fault::Usage(format!("--{flag} 必须是正整数")))?,
        None => default,
    };
    if value == 0 {
        return Err(Fault::Usage(format!("--{flag} 必须 ≥ 1")));
    }
    Ok(value)
}

fn stamp_code_version(meta: &mut serde_json::Map<String, Value>) {
    if let Some(version) = option_env!("ATLAS_CODE_VERSION") {
        meta.insert("code_version".into(), Value::from(version));
    }
}

fn write_value(value: &Value, out: Option<&Path>, as_json: bool) -> Result<(), Fault> {
    let _ = as_json;
    match out {
        Some(path) => crate::jsonio::write_json(path, value),
        None => {
            let text = serde_json::to_string_pretty(value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
