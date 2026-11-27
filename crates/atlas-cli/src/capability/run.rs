//! `capability run`: execute one plan or several discovery targets as one
//! shared demand graph. Every target keeps its own plan law; plans are merged
//! only after validation and structurally identical cells are evaluated once.
//!
//! `--receipt` writes the execution as `atlas.shared_plan_receipt/1` — the plan that ran, the
//! result it produced and the conditions it ran under. That artifact is the only
//! acceptable support for `capability crystallize`: repeated paths must come from
//! recorded runs, never from a hand-written claim.

use super::write_value;
use crate::{Args, Fault};
use atlas_assembly::{
    merge_shared_plans, run_shared_plan_with_options_and_bridge, Catalog, SharedPlan, TypedValue,
};
use atlas_capability::{
    receipt_violations, CapabilityDiscovery, CapabilityPlan, PlanReceipt, SCHEMA_PLAN_RECEIPT,
};
use atlas_session::measurement::{session_violations, MeasurementSession};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub(super) fn run_capability_plan(args: &Args) -> Result<(), Fault> {
    let plans = load_run_plans(args)?;
    let (mut catalog, _) = crate::catalog::discover()?;
    let needs_worker_catalog = plans
        .iter()
        .any(|plan| plan.nodes.iter().any(|node| node.operation.starts_with("worker.")));
    let executor = crate::worker::lazy_shared_executor(None, None);
    catalog.set_worker_bridge(Some(executor.clone()));
    if needs_worker_catalog {
        crate::catalog::register_worker_operations(&mut catalog, executor.clone())?;
    }
    validate_plan_ports(&plans, &catalog)?;
    let supplied: BTreeMap<String, Value> = match args.flag("inputs") {
        Some(path) => crate::jsonio::read_json(path)?,
        None => BTreeMap::new(),
    };
    let session = load_session(args)?;
    let bindings: BTreeMap<String, String> = match args.flag("bindings") {
        Some(path) => crate::jsonio::read_json(path)?,
        None => BTreeMap::new(),
    };
    if !bindings.is_empty() && session.is_none() {
        return Err(Fault::Usage("--bindings 需要 --session".into()));
    }
    let mut declared: BTreeMap<&str, &str> = BTreeMap::new();
    for plan in &plans {
        for input in &plan.inputs {
            match declared.get(input.name.as_str()) {
                Some(schema) if *schema != input.schema.as_str() => {
                    return Err(Fault::Runtime(format!(
                        "输入 `{}` 在不同计划里声明了不同 schema：`{schema}` 与 `{}`",
                        input.name, input.schema
                    )));
                }
                Some(_) => {}
                None => {
                    declared.insert(input.name.as_str(), input.schema.as_str());
                }
            }
        }
    }
    if let Some(extra) = supplied
        .keys()
        .find(|name| !declared.contains_key(name.as_str()))
    {
        return Err(Fault::Usage(format!(
            "--inputs 里有计划未声明的输入 `{extra}`"
        )));
    }
    if let Some(extra) = bindings
        .keys()
        .find(|name| !declared.contains_key(name.as_str()))
    {
        return Err(Fault::Usage(format!(
            "--bindings 里有计划未声明的输入 `{extra}`"
        )));
    }
    if let Some(conflict) = bindings
        .keys()
        .find(|name| supplied.contains_key(name.as_str()))
    {
        return Err(Fault::Usage(format!(
            "输入 `{conflict}` 不能同时出现在 --inputs 与 --bindings"
        )));
    }
    let mut globals = BTreeMap::new();
    let mut input_sources = BTreeMap::new();
    let mut missing = Vec::new();
    let mut session_inputs = 0usize;
    // T2-13：同 schema 的多个具名输入不得靠 session 自动解析绑到同一份工件；
    // 必须用 --inputs/--bindings 逐名给值，缺值具名报错，不猜。
    let mut names_per_schema: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, schema) in &declared {
        *names_per_schema.entry(schema).or_default() += 1;
    }
    for (name, schema) in &declared {
        let typed = if let Some(value) = supplied.get(*name) {
            input_sources.insert((*name).to_string(), "explicit".into());
            TypedValue {
                schema: (*schema).to_string(),
                value: value.clone(),
            }
        } else if let Some(source) = bindings.get(*name) {
            let session = session.as_ref().expect("bindings require a session");
            match crate::measurement::input_from_artifact_source(session, source, schema) {
                Ok(value) => {
                    session_inputs += 1;
                    input_sources.insert((*name).to_string(), format!("binding:{source}"));
                    value
                }
                Err(reason) => {
                    return Err(Fault::Runtime(format!(
                        "绑定输入 `{name}`（{schema}）失败：{reason}"
                    )));
                }
            }
        } else if matches!(names_per_schema.get(schema).copied(), Some(count) if count > 1) {
            return Err(Fault::Runtime(format!(
                "输入 `{name}`（{schema}）与其他具名输入共享 schema；请用 --inputs 或 --bindings 逐名给值，session 自动解析不猜"
            )));
        } else if let Some(session) = &session {
            match crate::measurement::input_from_session(session, schema) {
                Ok(Some(value)) => {
                    session_inputs += 1;
                    input_sources.insert((*name).to_string(), format!("session:{schema}"));
                    value
                }
                Ok(None) => {
                    missing.push(format!("`{name}`（{schema}）"));
                    continue;
                }
                Err(reason) => {
                    return Err(Fault::Runtime(format!(
                        "从 session 解析输入 `{name}`（{schema}）失败：{reason}"
                    )));
                }
            }
        } else {
            missing.push(format!("`{name}`（{schema}）"));
            continue;
        };
        globals.insert((*name).to_string(), typed);
    }
    if !missing.is_empty() {
        let hint = match &session {
            Some(session) => format!(
                "--inputs 未给且 session `{}` 没有可用的 observed artifact",
                session.id
            ),
            None => "用 --inputs 给值，或用 --session 绑定已观测 artifacts".to_string(),
        };
        return Err(Fault::Runtime(format!(
            "缺少输入：{}；{hint}；不补默认值",
            missing.join("、")
        )));
    }
    let mut shared_plans = Vec::new();
    for plan in &plans {
        shared_plans.push(shared_plan_from(plan, &globals)?);
    }
    let shared = if shared_plans.len() == 1 {
        shared_plans.remove(0)
    } else {
        merge_shared_plans(&shared_plans).map_err(Fault::Runtime)?
    };
    let roots = shared.roots.clone();
    let cache_max_entries = args
        .flag("cache-max-entries")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|_| Fault::Usage("--cache-max-entries 必须是正整数".into()))?;
    if cache_max_entries == Some(0) {
        return Err(Fault::Usage("--cache-max-entries 必须 ≥ 1".into()));
    }
    let bridge = executor.as_ref() as &atlas_assembly::WorkerBridge<'_>;
    let mut result = run_shared_plan_with_options_and_bridge(
        &catalog,
        None,
        &shared,
        &roots,
        args.flag("cache").map(Path::new),
        cache_max_entries,
        Some(bridge),
    )
    .map_err(Fault::Runtime)?;
    if session_inputs > 0 {
        result.source_session = session.as_ref().map(|session| session.id.clone());
    }
    result.input_sources = input_sources;
    let mut receipt_seq: u64 = 0;
    if let Some(path) = args.flag("receipt") {
        let conditions = match args.flag("conditions") {
            Some(raw) => super::surface::parse_conditions(raw)?,
            None => BTreeMap::new(),
        };
        // 执行身份：进程启动时间 + 进程 id + 单调序号。它**故意**包含不可复算的时间
        // 成分——执行身份的职责是把「字节相同的两次独立执行」区分开（重试重读同一份
        // 回执仍按内容摘要折叠）；回执里的其余部分（plan/result/conditions）才要求
        // 逐字节可复算。
        receipt_seq += 1;
        let execution_id = format!(
            "run:{}:{}:{}",
            shared.id,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_nanos())
                .unwrap_or_default(),
            receipt_seq
        );
        let receipt = PlanReceipt {
            schema: SCHEMA_PLAN_RECEIPT.into(),
            plan: shared.clone(),
            result: result.clone(),
            conditions,
            execution_id: Some(execution_id),
            upstream: Vec::new(),
        };
        let violations = receipt_violations(&receipt);
        if !violations.is_empty() {
            return Err(Fault::Runtime(format!(
                "执行回执不合约：{}；不写出非法回执",
                violations.join("；")
            )));
        }
        crate::jsonio::write_json(Path::new(path), &receipt)?;
    }
    let value = serde_json::to_value(&result).map_err(|error| Fault::Runtime(error.to_string()))?;
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    if result.complete {
        Ok(())
    } else {
        Err(Fault::Runtime(
            "capability run 只产生部分结果；未完成 cell 保留原状态".into(),
        ))
    }
}

fn load_run_plans(args: &Args) -> Result<Vec<CapabilityPlan>, Fault> {
    match (args.flag("plan"), args.flag("discovery")) {
        (Some(_), Some(_)) => Err(Fault::Usage("--plan 与 --discovery 只能选一个".into())),
        (None, None) => Err(Fault::Usage(
            "capability run 需要 --plan，或 --discovery 与 --target/--all".into(),
        )),
        (Some(path), None) => {
            if args.flag("target").is_some() {
                return Err(Fault::Usage("--target 只与 --discovery 一起使用".into()));
            }
            if args.switch("all") {
                return Err(Fault::Usage("--all 只与 --discovery 一起使用".into()));
            }
            Ok(vec![crate::jsonio::read_json(path)?])
        }
        (None, Some(path)) => {
            let discovery: CapabilityDiscovery = crate::jsonio::read_json(path)?;
            if discovery.schema != atlas_capability::SCHEMA_CAPABILITY_DISCOVERY {
                return Err(Fault::Usage(format!(
                    "discovery schema 必须是 {}，得到 {}",
                    atlas_capability::SCHEMA_CAPABILITY_DISCOVERY,
                    discovery.schema
                )));
            }
            let mut seen = BTreeSet::new();
            let mut plans = Vec::new();
            if args.switch("all") {
                if args.flag("target").is_some() {
                    return Err(Fault::Usage("--all 与 --target 只能选一个".into()));
                }
                for item in &discovery.targets {
                    if let Some(plan) = &item.plan {
                        if seen.insert(item.schema.clone()) {
                            plans.push(plan.clone());
                        }
                    }
                }
                if plans.is_empty() {
                    return Err(Fault::Runtime(
                        "discovery 里没有带 plan 的目标；用 --no-plans/--summary 生成的发现不含计划"
                            .into(),
                    ));
                }
                return Ok(plans);
            }
            let target_list =
                args.required("target", "discovery 目标 schema（逗号分隔可给多个）")?;
            let mut missing = Vec::new();
            for target in target_list
                .split(',')
                .map(str::trim)
                .filter(|target| !target.is_empty())
            {
                if !seen.insert(target.to_string()) {
                    continue;
                }
                match discovery.targets.iter().find(|item| item.schema == target) {
                    Some(item) => match &item.plan {
                        Some(plan) => plans.push(plan.clone()),
                        None => missing.push(format!(
                            "`{target}` 没有 plan（discover 时用了 --no-plans/--summary）"
                        )),
                    },
                    None => missing.push(format!("`{target}` 不在 discovery 目标里")),
                }
            }
            if plans.is_empty() && missing.is_empty() {
                return Err(Fault::Usage("--target 至少要给一个 schema".into()));
            }
            if !missing.is_empty() {
                return Err(Fault::Runtime(format!(
                    "discovery 中没有可执行的目标：{}",
                    missing.join("；")
                )));
            }
            Ok(plans)
        }
    }
}

pub(super) fn validate_plan_ports(plans: &[CapabilityPlan], catalog: &Catalog) -> Result<(), Fault> {
    atlas_assembly::cooperate::validate_plan_ports(plans, catalog).map_err(Fault::Runtime)
}

pub(super) fn load_session(args: &Args) -> Result<Option<MeasurementSession>, Fault> {
    let Some(path) = args.flag("session") else {
        return Ok(None);
    };
    let session: MeasurementSession = crate::jsonio::read_json(path)?;
    let errors = session_violations(&session);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement session 不合约：{}",
            errors.join("；")
        )));
    }
    if session.forwards == 0 {
        return Err(Fault::Runtime(format!(
            "session `{}` 没有提取结果（forwards=0）；先运行 measurement capture",
            session.id
        )));
    }
    Ok(Some(session))
}

fn shared_plan_from(
    plan: &CapabilityPlan,
    globals: &BTreeMap<String, TypedValue>,
) -> Result<SharedPlan, Fault> {
    atlas_assembly::cooperate::shared_plan_from(plan, globals).map_err(|message| {
        if plan.schema != atlas_capability::SCHEMA_CAPABILITY_PLAN {
            Fault::Usage(message)
        } else {
            Fault::Runtime(message)
        }
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod availability_tests;
