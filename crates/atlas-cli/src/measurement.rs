//! `atlas measurement`: one extraction, shared artifacts, read-only consumers.
//!
//! `capture` invokes the Python worker exactly once and writes a
//! `atlas.measurement_session/1` manifest. `run` executes a consumer DAG with
//! catalog operations only; it never starts the worker and never loads a model.
//! `route` lists catalog operations whose output schema matches a wanted value
//! and reports which inputs the session can satisfy.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use atlas_assembly::{Availability, Catalog, Operation, ResultStatus, TypedValue};
use atlas_session::measurement::{
    parse_source, plan_violations, session_violations, MeasurementPlan, MeasurementRoute,
    MeasurementRouteCandidate, MeasurementRouteInput, MeasurementRun, MeasurementSession,
    MeasurementSource, MeasurementStep, MeasurementStepResult, SCHEMA_MEASUREMENT_ROUTE,
    SCHEMA_MEASUREMENT_RUN,
};
use serde_json::{json, Value};

use crate::jsonio::{emit, read_json};
use crate::{Args, Fault};

mod combine;
mod export;
mod session_inputs;

pub(crate) use session_inputs::{
    input_from_artifact_source, input_from_session, session_input_candidates, session_input_schemas,
};
use session_inputs::{resolve_input, session_can_satisfy, wrap_value, ResolvedInput};

const USAGE: &str = "\
用法：
  atlas measurement capture --dir <目录> --model <spec> --input-ids '<json数组>' \
      --capture <capture.taps.json> [--session-id <id>] [--device <dev>] [--seed N] \
      [--store <atlas-store根>] [--out <session.json>]
        调用 worker 一次：一次前向、多抽头、写 session.json 与不可变 artifacts；
        声明 --store 时 slice/full 载荷同时写入 atlas-store 布局
        （objects/<h2>/<digest>），IR 文档即可按 store+digest 取回求值
  atlas measurement capture --request <worker请求.json> --dir <目录> [--out <session.json>]
        直接提交完整 worker 请求（必须含 op=measurement、mode=capture）
  atlas measurement run --session <session.json> --plan <measurement_plan.json> [--out <run.json>]
        只经 Catalog 执行消费 DAG；不调用 worker、不加载模型
  atlas measurement route --session <session.json> --want <schema> [--out <route.json>]
        按声明枚举能产出该 schema 的组件候选，并标出哪些输入可由 session 满足
  atlas measurement plan --session <session.json> --want <schema> [--top-k N] \
      [--bindings <绑定.json>] [--out <plan.json>]
        自动把可满足的路由候选生成 measurement_plan；只生成计划，不执行
        多候选 schema 不静默选择：--bindings 按 schema 显式绑定 artifact 源
  atlas measurement combine --run <run.json> --session <session.json> [--schema <schema>] \
      --policy record|select [--select <step>] [--out <ensemble.json>]
        记录同 schema 的 top-k 结果；select 只做显式选择，不做隐藏加权
  atlas measurement export --session <session.json> --artifact <id> [--out <tensor.json>]
        把 capture 保留的 .bin 载荷按 artifact 的 dtype/shape 解码成 JSON 张量
        （atlas.value.tensor/1）；先校验内容摘要，错摘要 fail-closed
";

pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    match argv.first().map(String::as_str) {
        Some("capture") => capture(&argv[1..]),
        Some("run") => run_plan(&argv[1..]),
        Some("route") => route(&argv[1..]),
        Some("plan") => plan(&argv[1..]),
        Some("combine") => combine::combine(&argv[1..]),
        Some("export") => export::export_command(&argv[1..]),
        _ => Err(Fault::Usage(
            "measurement 需要 capture|run|route|plan|combine 子命令".into(),
        )),
    }
}

// ---------------------------------------------------------------------------
// capture
// ---------------------------------------------------------------------------
fn capture(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let dir = args
        .flag("dir")
        .or_else(|| args.flag("out-dir"))
        .ok_or_else(|| Fault::Usage("measurement capture 需要 --dir <会话目录>".into()))?;
    let session_dir = Path::new(dir);
    let mut request: Value = match args.flag("request") {
        Some(path) => read_json(path)?,
        None => json!({}),
    };
    let object = request
        .as_object_mut()
        .ok_or_else(|| Fault::Usage("--request 必须是 JSON 对象".into()))?;
    object.insert("op".into(), Value::from("measurement"));
    object.insert("mode".into(), Value::from("capture"));
    object.insert("out".into(), Value::from(dir));
    if let Some(model) = args.flag("model") {
        object.insert("model".into(), Value::from(model));
    }
    if let Some(ids) = args.flag("input-ids") {
        let parsed: Value = serde_json::from_str(ids)
            .map_err(|err| Fault::Usage(format!("--input-ids 不是 JSON 数组：{err}")))?;
        object.insert("input_ids".into(), parsed);
    }
    if let Some(path) = args.flag("capture").or_else(|| args.flag("declaration")) {
        object.insert("capture".into(), read_json::<Value, _>(path)?);
    }
    if let Some(session_id) = args.flag("session-id") {
        object.insert("session_id".into(), Value::from(session_id));
    }
    if let Some(store) = args.flag("store") {
        // R11 张量通道：载荷进 atlas-store 布局后，`atlas compute run` 能按
        // store+digest 取回真字节求值——capture 不再是「只能存不能算」的叶子。
        object.insert("store".into(), Value::from(store));
    }
    if let Some(device) = args.flag("device") {
        object.insert("device".into(), Value::from(device));
    }
    if let Some(seed) = args.flag("seed") {
        let seed: i64 = seed
            .parse()
            .map_err(|_| Fault::Usage("--seed 必须是整数".into()))?;
        object.insert("seed".into(), Value::from(seed));
    }
    if !object.contains_key("model") {
        return Err(Fault::Usage("measurement capture 需要 --model".into()));
    }
    if !object.contains_key("input_ids") {
        return Err(Fault::Usage("measurement capture 需要 --input-ids".into()));
    }
    if !object.contains_key("capture") {
        return Err(Fault::Usage("measurement capture 需要 --capture".into()));
    }

    let request_text = serde_json::to_string(&request)
        .map_err(|err| Fault::Runtime(format!("序列化 worker 请求失败：{err}")))?;
    let mut worker_args = vec!["--request".to_string(), request_text];
    for (flag, value) in [
        ("device", args.flag("device")),
        ("worker", args.flag("worker")),
        ("python", args.flag("python")),
    ] {
        if let Some(value) = value {
            worker_args.push(format!("--{flag}"));
            worker_args.push(value.to_string());
        }
    }
    crate::worker::cmd_worker(&worker_args)?;

    let session_path = session_dir.join("session.json");
    let session: MeasurementSession = read_json(&session_path)?;
    let errors = session_violations(&session);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement session 不合约：{}",
            errors.join("；")
        )));
    }
    emit(&args, &session)
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------
fn run_plan(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let session: MeasurementSession = read_json(args.required("session", "共享测量会话")?)?;
    ensure_extracted(&session)?;
    let plan: MeasurementPlan = read_json(args.required("plan", "消费计划")?)?;
    let errors = plan_violations(&plan, Some(&session));
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement plan 不合约：{}",
            errors.join("；")
        )));
    }
    let (catalog, _) = crate::catalog::discover()?;
    let order = topological_order(&plan)?;
    let mut values: BTreeMap<String, TypedValue> = BTreeMap::new();
    let mut results: BTreeMap<String, MeasurementStepResult> = BTreeMap::new();

    for step_id in order {
        let step = plan
            .steps
            .iter()
            .find(|item| item.id == step_id)
            .expect("topological order only contains plan steps");
        let Some(operation) = catalog.operation(&step.operation) else {
            results.insert(
                step.id.clone(),
                step_result(step, "unknown_operation", "operation is not in the catalog"),
            );
            continue;
        };
        if let Some((status, reason)) = policy_rejection(operation) {
            results.insert(step.id.clone(), step_result(step, status, &reason));
            continue;
        }
        let mut inputs: BTreeMap<String, TypedValue> = BTreeMap::new();
        let mut failure: Option<String> = None;
        for (role, source) in &step.inputs {
            let expected = operation
                .inputs
                .iter()
                .find(|port| port.name == *role)
                .map(|port| port.schema.clone());
            let Some(expected) = expected else {
                failure = Some(format!("operation has no input role `{role}`"));
                break;
            };
            match resolve_input(source, &session, &values) {
                Err(reason) => {
                    failure = Some(format!("input `{role}`: {reason}"));
                    break;
                }
                Ok(ResolvedInput::Typed(value)) => {
                    if value.schema == expected {
                        inputs.insert(role.clone(), value);
                    } else if expected == "atlas.value.json/1" {
                        inputs.insert(
                            role.clone(),
                            TypedValue {
                                schema: expected,
                                value: value.value,
                            },
                        );
                    } else {
                        failure = Some(format!(
                            "input `{role}` has schema `{}`, operation expects `{expected}`",
                            value.schema
                        ));
                        break;
                    }
                }
                Ok(ResolvedInput::Raw(value)) => match wrap_value(expected.as_str(), value) {
                    Ok(wrapped) => {
                        inputs.insert(role.clone(), wrapped);
                    }
                    Err(reason) => {
                        failure = Some(format!("input `{role}`: {reason}"));
                        break;
                    }
                },
            }
        }
        if let Some(reason) = failure {
            results.insert(step.id.clone(), step_result(step, "error", &reason));
            continue;
        }
        // T2-15：执行期重查跨端口约束（与 capability run 同源），
        // exactly_one 类操作不得被双绑定或空绑定放行。
        let bound: BTreeSet<String> = inputs.keys().cloned().collect();
        let constraints: Vec<atlas_capability::OperationConstraint> = operation
            .constraints
            .iter()
            .map(|constraint| atlas_capability::OperationConstraint {
                kind: constraint.kind.clone(),
                ports: constraint.ports.clone(),
            })
            .collect();
        if !atlas_capability::constraints_hold(&constraints, &bound) {
            let detail = constraints
                .iter()
                .filter(|constraint| {
                    !atlas_capability::kind_holds(&constraint.kind, &constraint.ports, &bound)
                })
                .map(|constraint| format!("{}({})", constraint.kind, constraint.ports.join(",")))
                .collect::<Vec<_>>()
                .join("; ");
            results.insert(
                step.id.clone(),
                step_result(step, "error", &format!("cross-port constraint violated: {detail}")),
            );
            continue;
        }

        let result = catalog.invoke(&step.operation, &inputs);
        let status = status_name(&result.status);
        if result.status == ResultStatus::Ready {
            let Some(output) = result.output else {
                results.insert(
                    step.id.clone(),
                    step_result(step, "error", "operation returned ready without a value"),
                );
                continue;
            };
            if output.schema != step.output_schema {
                results.insert(
                    step.id.clone(),
                    step_result(
                        step,
                        "schema_mismatch",
                        &format!(
                            "operation returned {}, expected {}",
                            output.schema, step.output_schema
                        ),
                    ),
                );
                continue;
            }
            values.insert(step.id.clone(), output.clone());
            results.insert(
                step.id.clone(),
                MeasurementStepResult {
                    status: status.into(),
                    operation: step.operation.clone(),
                    output_schema: step.output_schema.clone(),
                    output: Some(output.value),
                    reason: None,
                },
            );
        } else {
            let reason = result
                .issues
                .first()
                .map(|issue| issue.message.clone())
                .unwrap_or_else(|| "operation did not return ready".into());
            results.insert(step.id.clone(), step_result(step, status, &reason));
        }
    }

    let complete = plan
        .roots
        .iter()
        .all(|root| results.get(root).map(|item| item.status == "ready").unwrap_or(false));
    let run = MeasurementRun {
        schema: SCHEMA_MEASUREMENT_RUN.into(),
        session: session.id,
        plan: plan.id,
        forwards: session.forwards,
        complete,
        steps: results,
    };
    emit(&args, &run)?;
    if complete {
        Ok(())
    } else {
        Err(Fault::Runtime(
            "measurement plan 只产生部分结果；非 ready 步骤已保留原因".into(),
        ))
    }
}

// ---------------------------------------------------------------------------
// route
// ---------------------------------------------------------------------------
fn route(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let session: MeasurementSession = read_json(args.required("session", "共享测量会话")?)?;
    let errors = session_violations(&session);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement session 不合约：{}",
            errors.join("；")
        )));
    }
    let want = args.required("want", "目标输出 schema")?;
    let (catalog, _) = crate::catalog::discover()?;
    let candidates = route_candidates(&catalog, &session, want);
    let route = MeasurementRoute {
        schema: SCHEMA_MEASUREMENT_ROUTE.into(),
        session: session.id,
        want: want.into(),
        candidates,
    };
    emit(&args, &route)
}

fn route_candidates(
    catalog: &Catalog,
    session: &MeasurementSession,
    want: &str,
) -> Vec<MeasurementRouteCandidate> {
    let mut candidates = Vec::new();
    for operation in catalog.operations() {
        if operation.output.schema != want {
            continue;
        }
        if policy_rejection(&operation).is_some() {
            continue;
        }
        let inputs: Vec<MeasurementRouteInput> = operation
            .inputs
            .iter()
            .map(|port| MeasurementRouteInput {
                role: port.name.clone(),
                schema: port.schema.clone(),
                satisfied: session_can_satisfy(session, &port.schema),
                required: port.required,
            })
            .collect();
        // T2-15：与 capability plan 同语义——只有必需端口缺值才计 missing；
        // 可选端口缺值不淘汰候选。
        let missing = inputs
            .iter()
            .filter(|input| input.required && !input.satisfied)
            .count();
        // T2-15：跨端口约束按「所有可满足端口都绑定」的最好情形检查；
        // 最好情形仍不满足的候选具名拒绝，与 capability plan 的 constraints_hold 同源。
        let bound: BTreeSet<String> = inputs
            .iter()
            .filter(|input| input.satisfied)
            .map(|input| input.role.clone())
            .collect();
        let constraints: Vec<atlas_capability::OperationConstraint> = operation
            .constraints
            .iter()
            .map(|constraint| atlas_capability::OperationConstraint {
                kind: constraint.kind.clone(),
                ports: constraint.ports.clone(),
            })
            .collect();
        let blocked_by_constraint = if atlas_capability::constraints_hold(&constraints, &bound) {
            None
        } else {
            Some(
                constraints
                    .iter()
                    .filter(|constraint| {
                        !atlas_capability::kind_holds(&constraint.kind, &constraint.ports, &bound)
                    })
                    .map(|constraint| {
                        format!("{}({})", constraint.kind, constraint.ports.join(","))
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        };
        candidates.push(MeasurementRouteCandidate {
            operation: operation.id.clone(),
            component: operation.component.clone(),
            inputs,
            missing,
            blocked_by_constraint,
        });
    }
    candidates.sort_by(|a, b| {
        a.missing
            .cmp(&b.missing)
            .then_with(|| a.operation.cmp(&b.operation))
    });
    candidates
}

/// The auto-execution policy shared by route, plan and run: only read-only,
/// deterministic, available operations may consume a session automatically.
fn policy_rejection(operation: &Operation) -> Option<(&'static str, String)> {
    if !operation.read_only {
        return Some((
            "action_rejected",
            format!("operation `{}` is not read-only", operation.id),
        ));
    }
    if !operation.deterministic {
        return Some((
            "nondeterministic_rejected",
            format!(
                "operation `{}` is not deterministic; measurement plans require reproducible steps",
                operation.id
            ),
        ));
    }
    if operation.availability != Availability::Ready {
        let reason = operation
            .missing
            .clone()
            .unwrap_or_else(|| "implementation unavailable".into());
        return Some((
            "unavailable",
            format!("operation `{}` 当前不可用：{reason}", operation.id),
        ));
    }
    None
}

fn plan(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let session: MeasurementSession = read_json(args.required("session", "共享测量会话")?)?;
    let errors = session_violations(&session);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement session 不合约：{}",
            errors.join("；")
        )));
    }
    ensure_extracted(&session)?;
    let want = args.required("want", "目标输出 schema")?;
    let top_k: usize = args
        .flag("top-k")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| Fault::Usage("--top-k 必须是正整数".into()))
        })
        .transpose()?
        .unwrap_or(1);
    if top_k == 0 {
        return Err(Fault::Usage("--top-k 必须 ≥ 1".into()));
    }

    let bindings = plan_bindings(&args, &session)?;
    let (catalog, _) = crate::catalog::discover()?;
    let candidates = route_candidates(&catalog, &session, want);
    let needed: BTreeSet<&str> = candidates
        .iter()
        .flat_map(|candidate| candidate.inputs.iter().map(|input| input.schema.as_str()))
        .collect();
    if let Some(extra) = bindings
        .keys()
        .find(|schema| !needed.contains(schema.as_str()))
    {
        return Err(Fault::Usage(format!(
            "--bindings 里的 schema `{extra}` 不是 `{want}` 任何候选的输入"
        )));
    }

    let mut steps = Vec::new();
    let mut ambiguous: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for candidate in candidates
        .into_iter()
        .filter(|candidate| candidate.missing == 0 && candidate.blocked_by_constraint.is_none())
    {
        if steps.len() >= top_k {
            break;
        }
        let mut inputs = BTreeMap::new();
        let mut mapped = true;
        for input in &candidate.inputs {
            if let Some(source) = bindings.get(&input.schema) {
                inputs.insert(input.role.clone(), source.clone());
                continue;
            }
            match session_input_candidates(&session, &input.schema).as_slice() {
                [source] => {
                    inputs.insert(input.role.clone(), source.clone());
                }
                [] => {
                    // T2-15：可选端口缺值不淘汰候选，与 capability plan 一致。
                    if input.required {
                        mapped = false;
                        break;
                    }
                }
                many => {
                    if input.required {
                        ambiguous
                            .entry(input.schema.clone())
                            .or_insert_with(|| many.to_vec());
                        mapped = false;
                        break;
                    }
                }
            }
        }
        if !mapped {
            continue;
        }
        // T2-15：跨端口约束按实际绑定的角色重查（与 capability run 同源）。
        if let Some(operation) = catalog.operation(&candidate.operation) {
            let bound: BTreeSet<String> = inputs.keys().cloned().collect();
            let constraints: Vec<atlas_capability::OperationConstraint> = operation
                .constraints
                .iter()
                .map(|constraint| atlas_capability::OperationConstraint {
                    kind: constraint.kind.clone(),
                    ports: constraint.ports.clone(),
                })
                .collect();
            if !atlas_capability::constraints_hold(&constraints, &bound) {
                continue;
            }
        }
        let id = format!("route_{}_{}", steps.len(), sanitize(&candidate.operation));
        steps.push(MeasurementStep {
            id,
            operation: candidate.operation,
            inputs,
            output_schema: want.into(),
            semantic_key: String::new(),
            effect: "read".into(),
        });
    }
    if steps.is_empty() {
        let mut message = format!(
            "没有可由 session 自动满足的 `{want}` 路由；先看 `atlas measurement route`"
        );
        for (schema, sources) in &ambiguous {
            message.push_str(&format!(
                "；schema `{schema}` has {} candidate artifact values ({})；用 --bindings 选择一个",
                sources.len(),
                sources.join(", ")
            ));
        }
        return Err(Fault::Runtime(message));
    }
    let roots: Vec<String> = steps.iter().map(|step| step.id.clone()).collect();
    let plan = MeasurementPlan {
        schema: "atlas.measurement_plan/1".into(),
        id: format!("measurement-plan-{}", roots.len()),
        session: session.id.clone(),
        steps,
        roots,
    };
    let errors = plan_violations(&plan, Some(&session));
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "自动生成的 measurement plan 不合约：{}",
            errors.join("；")
        )));
    }
    emit(&args, &plan)
}

/// Parse `--bindings` as a schema -> artifact-source object. Every binding must
/// resolve against an observed artifact now, so a generated plan never carries
/// a source that `measurement run` would reject.
fn plan_bindings(
    args: &Args,
    session: &MeasurementSession,
) -> Result<BTreeMap<String, String>, Fault> {
    let Some(path) = args.flag("bindings") else {
        return Ok(BTreeMap::new());
    };
    let value: Value = read_json(path)?;
    let object = value.as_object().ok_or_else(|| {
        Fault::Usage("--bindings 必须是 JSON 对象（schema -> artifact 源）".into())
    })?;
    let mut out = BTreeMap::new();
    for (schema, source) in object {
        let source = source.as_str().ok_or_else(|| {
            Fault::Usage(format!("--bindings 的 `{schema}` 必须是字符串源"))
        })?;
        input_from_artifact_source(session, source, schema).map_err(|reason| {
            Fault::Usage(format!(
                "--bindings 的 schema `{schema}` 绑定 `{source}` 无法解析：{reason}"
            ))
        })?;
        out.insert(schema.clone(), source.to_string());
    }
    Ok(out)
}

pub(super) fn sanitize(value: &str) -> String {    let mut out = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

pub(super) fn ensure_extracted(session: &MeasurementSession) -> Result<(), Fault> {
    if session.forwards == 0 {
        return Err(Fault::Runtime(format!(
            "session `{}` 没有提取结果（forwards=0）；先运行 measurement capture",
            session.id
        )));
    }
    Ok(())
}

fn step_result(step: &MeasurementStep, status: &str, reason: &str) -> MeasurementStepResult {
    MeasurementStepResult {
        status: status.into(),
        operation: step.operation.clone(),
        output_schema: step.output_schema.clone(),
        output: None,
        reason: Some(reason.into()),
    }
}

fn status_name(status: &ResultStatus) -> &'static str {
    match status {
        ResultStatus::Ready => "ready",
        ResultStatus::NeedsInput => "needs_input",
        ResultStatus::NeedsComponent => "needs_component",
        ResultStatus::Undetermined => "undetermined",
        ResultStatus::Error => "error",
    }
}

fn topological_order(plan: &MeasurementPlan) -> Result<Vec<String>, Fault> {
    fn visit(
        id: &str,
        steps: &BTreeMap<&str, &MeasurementStep>,
        done: &mut BTreeSet<String>,
        temp: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) -> Result<(), Fault> {
        if done.contains(id) {
            return Ok(());
        }
        if !temp.insert(id.to_string()) {
            return Err(Fault::Runtime(format!("measurement plan cycle at `{id}`")));
        }
        let step = steps
            .get(id)
            .ok_or_else(|| Fault::Runtime(format!("unknown step `{id}`")))?;
        for source in step.inputs.values() {
            if let Ok(MeasurementSource::Cell(dep)) = parse_source(source) {
                visit(dep, steps, done, temp, order)?;
            }
        }
        temp.remove(id);
        done.insert(id.to_string());
        order.push(id.to_string());
        Ok(())
    }

    let steps: BTreeMap<&str, &MeasurementStep> = plan
        .steps
        .iter()
        .map(|step| (step.id.as_str(), step))
        .collect();
    let mut done = BTreeSet::new();
    let mut temp = BTreeSet::new();
    let mut order = Vec::new();
    let roots: Vec<&str> = if plan.roots.is_empty() {
        plan.steps.iter().map(|step| step.id.as_str()).collect()
    } else {
        plan.roots.iter().map(String::as_str).collect()
    };
    for root in roots {
        visit(root, &steps, &mut done, &mut temp, &mut order)?;
    }
    Ok(order)
}

#[cfg(test)]
mod tests;
