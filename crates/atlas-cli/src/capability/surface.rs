//! The capability graph's own questions, answered from the live catalog:
//! `closure` (what can still be derived from what I hold), `crystallize` (which repeated
//! paths deserve a name) and `basis` (which minimal L1 taps cover the wants).
//!
//! These commands do not re-implement the algorithms. They assemble the declared inputs —
//! the current operation surface, the catalog's operation versions, the execution
//! receipts — and invoke the component operations through `Catalog`, so each artifact
//! records the exact surface it was computed from and `atlas check` can replay it.

use super::{operation_specs, run, stamp_code_version, write_value};
use crate::{Args, Fault};
use atlas_assembly::{Catalog, TypedValue};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Schemas held from `--available` plus the observed artifacts of `--session`.
fn held_schemas(args: &Args) -> Result<(BTreeSet<String>, Option<String>, Vec<String>), Fault> {
    let mut held: BTreeSet<String> = BTreeSet::new();
    if let Some(raw) = args.flag("available") {
        held.extend(split_list(raw));
    }
    let session = run::load_session(args)?;
    let mut session_schemas: Vec<String> = Vec::new();
    match &session {
        Some(session) => {
            let schemas = crate::measurement::session_input_schemas(session);
            if schemas.is_empty() {
                return Err(Fault::Runtime(format!(
                    "session `{}` 没有 observed artifact；先运行 measurement capture，或用 --available 显式给出已持有的 schema",
                    session.id
                )));
            }
            session_schemas = schemas.iter().cloned().collect();
            held.extend(schemas);
            Ok((held, Some(session.id.clone()), session_schemas))
        }
        None => Ok((held, None, session_schemas)),
    }
}

/// `atlas capability closure`: the fixed point of the current operation surface over the
/// values the caller already holds.
pub(super) fn closure_capabilities(args: &Args) -> Result<(), Fault> {
    let (held, source_session, session_schemas) = held_schemas(args)?;
    if held.is_empty() {
        return Err(Fault::Usage(
            "capability closure 需要 --available <schema[,schema]> 和/或 --session <session.json>"
                .into(),
        ));
    }
    let (catalog, approved) = crate::catalog::discover()?;
    let operations = operation_specs(&catalog)?;
    let mut request = json!({
        "schema": atlas_capability::SCHEMA_CLOSURE_REQUEST,
        "available": held.iter().cloned().collect::<Vec<String>>(),
        "operations": operations,
    });
    if let Some(raw) = args.flag("depth") {
        request["max_depth"] = json!(budget(raw, "depth")?);
    }
    if let Some(raw) = args.flag("max-nodes") {
        request["max_nodes"] = json!(budget(raw, "max-nodes")?);
    }
    let mut value = invoke(
        &catalog,
        "capability.closure",
        "request",
        atlas_capability::SCHEMA_CLOSURE_REQUEST,
        request,
    )?;
    stamp(
        &mut value,
        &approved,
        source_session,
        session_schemas,
        held.len(),
    );
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    if value["truncated"].as_bool() == Some(true) {
        let frontier = value["frontier"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("、")
            })
            .unwrap_or_default();
        eprintln!(
            "capability closure 被预算截断：frontier=[{frontier}] 是未展开的边界，不是不可达；加大 --depth / --max-nodes 才能继续"
        );
    }
    Ok(())
}

/// `atlas capability crystallize`: mine repeated execution receipts for a composition
/// proposal. Support comes from recorded runs only.
pub(super) fn crystallize_capabilities(args: &Args) -> Result<(), Fault> {
    let mut receipts: Vec<Value> = Vec::new();
    if let Some(path) = args.flag("collection") {
        let collection: Value = crate::jsonio::read_json(Path::new(path))?;
        let witnesses = collection["witnesses"].as_array().ok_or_else(|| {
            Fault::Runtime(format!(
                "`{path}` 不是 atlas.receipt_collection/1：缺 witnesses；先跑 atlas capability collect-receipts"
            ))
        })?;
        for witness in witnesses {
            let receipt = witness["receipt"].clone();
            if !receipt.is_object() {
                return Err(Fault::Runtime(format!(
                    "`{path}` 的见证缺内嵌 receipt；见证必须自带完整回执才能离线复算"
                )));
            }
            receipts.push(receipt);
        }
    } else {
        let raw = args.required(
            "receipt",
            "查找重复路径需要执行记录。用 --receipt 指定 atlas capability run --receipt 生成的文件，多个文件用逗号分隔。也可用 --collection 指定已去重的记录集合。",
        )?;
        let mut paths = split_list(raw);
        if paths.is_empty() {
            return Err(Fault::Usage("--receipt 至少要给一份回执文件".into()));
        }
        paths.sort();
        paths.dedup();
        for path in &paths {
            receipts.push(crate::jsonio::read_json(Path::new(path))?);
        }
    }
    let threshold = args.number::<usize>(
        "threshold",
        "支持度阈值（策略参数必须由调用方给出，不给默认值）",
    )?;
    let (catalog, approved) = crate::catalog::discover()?;
    let mut versions = Map::new();
    for operation in receipt_operations(&receipts) {
        if let Some(record) = catalog.operation(&operation) {
            versions.insert(operation, json!(record.version));
        }
    }
    let request = json!({
        "schema": atlas_capability::SCHEMA_CRYSTALLIZE_REQUEST,
        "receipts": receipts,
        "threshold": threshold,
        "operation_versions": Value::Object(versions),
    });
    let mut value = invoke(
        &catalog,
        "capability.crystallize",
        "request",
        atlas_capability::SCHEMA_CRYSTALLIZE_REQUEST,
        request,
    )?;
    stamp(&mut value, &approved, None, Vec::new(), receipts.len());
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    let candidates = value["candidates"]
        .as_array()
        .map(|items| items.len())
        .unwrap_or_default();
    if candidates > 0 {
        eprintln!(
            "capability crystallize 给出 {candidates} 条组合提案；提案不是能力：先 atlas component define 过静态校验，再由用户把定义放入 ATLAS_COMPOSITIONS 才算注册"
        );
    }
    if let Some(rejected) = value
        .get("meta")
        .and_then(|meta| meta.get("rejected_receipts"))
        .and_then(Value::as_array)
    {
        if !rejected.is_empty() {
            eprintln!(
                "capability crystallize 拒绝 {} 份不自证同一执行的回执；查看 meta.rejected_receipts",
                rejected.len()
            );
        }
    }
    Ok(())
}

/// `atlas capability collect-receipts`: 把入口层读出的回执校验、筛选、按内容摘要去重，
/// 产出可寻址的共享可执行见证。读文件在这里，判定全在组件里（核不读盘、不发明回执）。
pub(super) fn collect_receipts_capabilities(args: &Args) -> Result<(), Fault> {
    let raw = args.required(
        "receipt",
        "回执文件（atlas capability run --receipt 产出，逗号分隔可给多份；同内容重复出现由核按摘要去重）",
    )?;
    let paths = split_list(raw);
    if paths.is_empty() {
        return Err(Fault::Usage("--receipt 至少要给一份回执文件".into()));
    }
    let refs: Vec<String> = match args.flag("source-refs") {
        Some(raw) => split_list(raw),
        None => paths.iter().map(|path| format!("file:{path}")).collect(),
    };
    if refs.len() != paths.len() {
        return Err(Fault::Usage(format!(
            "--source-refs 给了 {} 个地址，--receipt 给了 {} 份文件；必须一一对应",
            refs.len(),
            paths.len()
        )));
    }
    let mut sources = Vec::new();
    for (path, source_ref) in paths.iter().zip(refs.iter()) {
        let receipt: Value = crate::jsonio::read_json(Path::new(path))?;
        sources.push(json!({"source_ref": source_ref, "receipt": receipt}));
    }
    let mut conditions = Map::new();
    if let Some(raw) = args.flag("conditions") {
        for pair in split_list(raw) {
            let (key, value) = pair.split_once('=').ok_or_else(|| {
                Fault::Usage(format!("--conditions 需要 k=v 形式，得到 `{pair}`"))
            })?;
            conditions.insert(key.to_string(), json!(value));
        }
    }
    let request = json!({
        "schema": atlas_capability::SCHEMA_RECEIPT_COLLECTION_REQUEST,
        "sources": sources,
        "filter": {
            "plan_ids": args.flag("plan-ids").map(split_list).unwrap_or_default(),
            "roots": args.flag("roots").map(split_list).unwrap_or_default(),
            "conditions": Value::Object(conditions),
        },
        "provenance": "cli:capability collect-receipts",
    });
    let (catalog, approved) = crate::catalog::discover()?;
    let mut value = invoke(
        &catalog,
        "capability.collect_receipts",
        "request",
        atlas_capability::SCHEMA_RECEIPT_COLLECTION_REQUEST,
        request,
    )?;
    stamp(&mut value, &approved, None, Vec::new(), paths.len());
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    let unique = value["counts"]["unique"].as_u64().unwrap_or_default();
    let rejected = value["counts"]["rejected"].as_u64().unwrap_or_default();
    let duplicate_extra = value["counts"]["duplicate_extra"].as_u64().unwrap_or_default();
    eprintln!(
        "capability collect-receipts：{unique} 条唯一见证（同内容重复 {duplicate_extra} 条已去重，拒绝 {rejected} 条具名留在 rejected）；见证内嵌完整回执，可按摘要离线复算，atlas capability crystallize --collection 直接消费"
    );
    Ok(())
}

/// `atlas capability basis-cost-select`: 声明成本与逐维预算下的测量基选择。
/// 目标成本维由调用方声明；核不发明权重、不聚合成总分、缺成本不补 0。
pub(super) fn basis_cost_select_capabilities(args: &Args) -> Result<(), Fault> {
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    if let Some(raw) = args.flag("candidates") {
        candidates.extend(split_list(raw));
    }
    let (held, source_session, session_schemas) = held_schemas(args)?;
    candidates.extend(held);
    if candidates.is_empty() {
        return Err(Fault::Usage(
            "capability basis-cost-select 需要 --candidates <L1 schema[,schema]> 和/或 --session <session.json>"
                .into(),
        ));
    }
    let targets = split_list(args.required("targets", "要覆盖的 wants（目标 schema）")?);
    if targets.is_empty() {
        return Err(Fault::Usage("--targets 至少要给一个 schema".into()));
    }
    let exact_limit = args.number::<usize>(
        "exact-limit",
        "精确子集搜索的候选数上限（策略参数必须由调用方给出，不给默认值）",
    )?;
    let costs_path = args.required(
        "costs",
        "逐 tap 成本声明 JSON（tap → 成本维；维名与取值全是声明数据）",
    )?;
    let costs: Value = crate::jsonio::read_json(Path::new(costs_path))?;
    if !costs.is_object() {
        return Err(Fault::Runtime(format!(
            "`{costs_path}` 必须是 tap → 成本维的对象"
        )));
    }
    let objective = args.required(
        "objective",
        "要最小化的成本维名（单轴，由调用方声明；核不发明权重、不聚合成总分）",
    )?;
    let mut budgets = Map::new();
    if let Some(raw) = args.flag("budgets") {
        for pair in split_list(raw) {
            let (dim, limit) = pair.split_once('=').ok_or_else(|| {
                Fault::Usage(format!("--budgets 需要 k=v 形式，得到 `{pair}`"))
            })?;
            let number: f64 = limit.parse().map_err(|_| {
                Fault::Usage(format!("--budgets 的 `{dim}` 上限必须是数字，得到 `{limit}`"))
            })?;
            budgets.insert(dim.to_string(), json!(number));
        }
    }
    let (catalog, approved) = crate::catalog::discover()?;
    let operations = operation_specs(&catalog)?;
    let request = json!({
        "schema": atlas_capability::SCHEMA_BASIS_COST_SELECT_REQUEST,
        "basis": {
            "schema": atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST,
            "candidates": candidates.iter().cloned().collect::<Vec<String>>(),
            "targets": targets,
            "operations": operations,
            "exact_limit": exact_limit,
        },
        "costs": costs,
        "objective": objective,
        "budgets": Value::Object(budgets),
        "provenance": "cli:capability basis-cost-select",
    });
    let mut value = invoke(
        &catalog,
        "capability.basis_cost_select",
        "request",
        atlas_capability::SCHEMA_BASIS_COST_SELECT_REQUEST,
        request,
    )?;
    stamp(
        &mut value,
        &approved,
        source_session,
        session_schemas,
        candidates.len(),
    );
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    let selected = value["selected"]
        .as_array()
        .map(|items| items.len())
        .unwrap_or_default();
    let unpriced = value["unpriced"]
        .as_array()
        .map(|items| items.len())
        .unwrap_or_default();
    eprintln!(
        "capability basis-cost-select：选中 {selected} 个 tap（缺成本被排除 {unpriced} 个，点名在 unpriced）；目标轴 `{objective}` 由调用方声明，核不发明权重"
    );
    if value["complete"].as_bool() == Some(false) {
        let frontier = value["frontier"]
            .as_array()
            .map(|items| items.len())
            .unwrap_or_default();
        eprintln!(
            "capability basis-cost-select 未覆盖全部 wants：缺口逐条带原因在 uncovered_q；可行前沿 {frontier} 条（贪心模式不产前沿）"
        );
    }
    Ok(())
}

/// `atlas capability basis`: the minimal L1 tap set that still covers every want.
pub(super) fn basis_capabilities(args: &Args) -> Result<(), Fault> {
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    if let Some(raw) = args.flag("candidates") {
        candidates.extend(split_list(raw));
    }
    let (held, source_session, session_schemas) = held_schemas(args)?;
    candidates.extend(held);
    if candidates.is_empty() {
        return Err(Fault::Usage(
            "capability basis 需要 --candidates <L1 schema[,schema]> 和/或 --session <session.json>"
                .into(),
        ));
    }
    let targets_raw = args.required("targets", "要覆盖的 wants（目标 schema）")?;
    let targets = split_list(targets_raw);
    if targets.is_empty() {
        return Err(Fault::Usage("--targets 至少要给一个 schema".into()));
    }
    let exact_limit = args.number::<usize>(
        "exact-limit",
        "精确子集搜索的候选数上限（策略参数必须由调用方给出，不给默认值）",
    )?;
    let (catalog, approved) = crate::catalog::discover()?;
    let operations = operation_specs(&catalog)?;
    let request = json!({
        "schema": atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST,
        "candidates": candidates.iter().cloned().collect::<Vec<String>>(),
        "targets": targets,
        "operations": operations,
        "exact_limit": exact_limit,
    });
    let mut value = invoke(
        &catalog,
        "capability.basis",
        "request",
        atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST,
        request,
    )?;
    stamp(
        &mut value,
        &approved,
        source_session,
        session_schemas,
        candidates.len(),
    );
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    if value["complete"].as_bool() == Some(false) {
        let gaps = value["uncovered_q"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let schema = item["schema"].as_str()?;
                        Some(format!("{schema}({})", item["reason"].as_str()?))
                    })
                    .collect::<Vec<_>>()
                    .join("、")
            })
            .unwrap_or_default();
        eprintln!("capability basis 没有覆盖全部 wants：{gaps}；缺口保留在产物里，不补测量");
    }
    Ok(())
}

/// Split a comma-separated list, trimming and dropping empties.
pub(crate) fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect()
}

/// Parse `--conditions k=v[,k=v]`. Keys and values are open vocabulary; empties are refused.
pub(crate) fn parse_conditions(raw: &str) -> Result<BTreeMap<String, String>, Fault> {
    let mut conditions: BTreeMap<String, String> = BTreeMap::new();
    for item in split_list(raw) {
        let (key, value) = item
            .split_once('=')
            .ok_or_else(|| Fault::Usage(format!("--conditions 的 `{item}` 不是 key=value")))?;
        if key.trim().is_empty() || value.trim().is_empty() {
            return Err(Fault::Usage(format!(
                "--conditions 的 `{item}` 键或值为空；条件必须由调用方声明"
            )));
        }
        conditions.insert(key.trim().to_string(), value.trim().to_string());
    }
    Ok(conditions)
}

/// A budget must be a positive integer; 0 is not "unlimited".
fn budget(raw: &str, name: &str) -> Result<usize, Fault> {
    let value = raw
        .parse::<usize>()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是正整数")))?;
    if value == 0 {
        return Err(Fault::Usage(format!("--{name} 必须 ≥ 1")));
    }
    Ok(value)
}

/// Operation ids referenced by the receipts, in deterministic order.
fn receipt_operations(receipts: &[Value]) -> Vec<String> {
    let mut ids: BTreeSet<String> = BTreeSet::new();
    for receipt in receipts {
        if let Some(nodes) = receipt.pointer("/plan/nodes").and_then(Value::as_array) {
            for node in nodes {
                if let Some(operation) = node["operation"].as_str() {
                    ids.insert(operation.to_string());
                }
            }
        }
    }
    ids.into_iter().collect()
}

/// Invoke one capability operation through the catalog and return its output value.
fn invoke(
    catalog: &Catalog,
    operation: &str,
    port: &str,
    port_schema: &str,
    payload: Value,
) -> Result<Value, Fault> {
    let mut inputs: BTreeMap<String, TypedValue> = BTreeMap::new();
    inputs.insert(
        port.to_string(),
        TypedValue {
            schema: port_schema.to_string(),
            value: payload,
        },
    );
    let result = catalog.invoke(operation, &inputs);
    if result.status != atlas_assembly::ResultStatus::Ready {
        let detail = result
            .issues
            .iter()
            .map(|issue| format!("{}@{}：{}（{}）", issue.code, issue.path, issue.message, issue.unlock))
            .collect::<Vec<_>>()
            .join("；");
        return Err(Fault::Runtime(format!(
            "`{operation}` 未产生 ready 值：{}",
            if detail.is_empty() {
                format!("{:?}", result.status)
            } else {
                detail
            }
        )));
    }
    result
        .output
        .map(|value| value.value)
        .ok_or_else(|| Fault::Runtime(format!("`{operation}` 声明 ready 但没有输出值")))
}

/// Record which surface produced the artifact: approved compositions, the session that
/// supplied values, how many inputs the caller declared, and the build version.
fn stamp(
    value: &mut Value,
    approved: &[String],
    source_session: Option<String>,
    session_schemas: Vec<String>,
    surface_inputs: usize,
) {
    if !value.is_object() {
        return;
    }
    let meta = value
        .as_object_mut()
        .expect("artifact is an object")
        .entry("meta")
        .or_insert_with(|| json!({}));
    if !meta.is_object() {
        *meta = json!({});
    }
    let map = meta
        .as_object_mut()
        .expect("meta defaults to an object");
    stamp_code_version(map);
    map.insert("surface_inputs".into(), json!(surface_inputs));
    map.insert("approved_compositions".into(), json!(approved));
    if let Some(session) = source_session {
        map.insert("source_session".into(), Value::String(session));
    }
    if !session_schemas.is_empty() {
        map.insert("session_schemas".into(), json!(session_schemas));
    }
}

#[cfg(test)]
mod tests;
