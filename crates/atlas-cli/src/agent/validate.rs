//! 声明式 Agent 程序的静态验证；不创建任务、不执行步骤、不写产物。

use std::collections::{BTreeMap, BTreeSet};

use atlas_assembly::{port_constraints_hold, InputValue};
use serde_json::{json, Value};

use super::hooks::{HookAction, HookSpec};
use super::task::{live_step, worker_step, Action, StepCondition, StepRequest, TaskRequest, REQUEST_SCHEMA};
use crate::Fault;

pub(super) fn ensure_valid(request: &TaskRequest) -> Result<(), Fault> {
    let report = report(request)?;
    if report["valid"] == true {
        return Ok(());
    }
    let detail = report["issues"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|issue| {
            format!(
                "{} [{}]",
                issue["message"].as_str().unwrap_or("未知问题"),
                issue["code"].as_str().unwrap_or("invalid")
            )
        })
        .collect::<Vec<_>>()
        .join("；");
    Err(Fault::Usage(format!("任务程序未通过验证：{detail}")))
}

pub(super) fn report(request: &TaskRequest) -> Result<Value, Fault> {
    let cwd = std::env::current_dir().map_err(super::task::runtime)?;
    let base = request.workspace.as_ref().map_or_else(|| super::workspace_path(&cwd), |path| cwd.join(path));
    let (catalog, _, _) = crate::catalog::discover_in(&base)?;
    let mut issues = Vec::new();
    if request.schema != REQUEST_SCHEMA {
        issue(
            &mut issues,
            "schema_mismatch",
            "schema",
            format!("请求 schema 必须是 {REQUEST_SCHEMA}"),
        );
    }
    if request.id.trim().is_empty() {
        issue(&mut issues, "missing_id", "id", "任务 id 不能为空");
    }
    if request.goal.trim().is_empty() {
        issue(&mut issues, "missing_goal", "goal", "任务 goal 不能为空");
    }

    let mut previous = BTreeSet::new();
    let mut live_boundaries = BTreeMap::new();
    let mut output_schemas = BTreeMap::new();
    let mut bindable = BTreeSet::new();
    let mut summaries = Vec::new();
    if request.solve.is_some() {
        match catalog.operation("capability.cooperate") {
            Some(operation) => {
                output_schemas.insert(
                    "capability.cooperate".to_string(),
                    operation.output.schema.clone(),
                );
            }
            None => issue(
                &mut issues,
                "unknown_operation",
                "solve",
                "当前 catalog 没有操作 `capability.cooperate`",
            ),
        }
        previous.insert("capability.cooperate".to_string());
        bindable.insert("capability.cooperate".to_string());
        summaries.push(json!({"id": "capability.cooperate", "kind": "invoke", "operation": "capability.cooperate"}));
    }

    let all_step_ids: BTreeSet<String> = request
        .steps
        .iter()
        .map(|s| s.id.clone())
        .filter(|id| !id.trim().is_empty())
        .chain(request.solve.as_ref().map(|_| "capability.cooperate".to_string()))
        .collect();

    for (index, hook) in request.hooks.iter().enumerate() {
        validate_hook(hook, &format!("hooks[{index}]"), &catalog, &all_step_ids, &mut issues);
    }

    for (index, step) in request.steps.iter().enumerate() {
        let path = format!("steps[{index}]");
        validate_step_id(step, &path, &previous, &mut issues);
        for (dep_idx, dep) in step.depends_on.iter().enumerate() {
            if dep == &step.id {
                issue(&mut issues, "self_dependency", format!("{path}.depends_on[{dep_idx}]"), format!("步骤 `{}` 不能依赖自身", step.id));
            } else if !all_step_ids.contains(dep) {
                issue(&mut issues, "unknown_dependency", format!("{path}.depends_on[{dep_idx}]"), format!("depends_on 引用了不存在的步骤 `{dep}`"));
            }
        }
        if let Some(cond) = &step.when {
            validate_condition(cond, &format!("{path}.when"), &all_step_ids, &mut issues);
        }
        if let Some(loop_spec) = &step.loop_spec {
            if loop_spec.max_iterations == 0 {
                issue(&mut issues, "invalid_loop", format!("{path}.loop_spec.max_iterations"), "loop_spec.max_iterations 必须 ≥ 1");
            }
            if let Some(until) = &loop_spec.until {
                validate_condition(until, &format!("{path}.loop_spec.until"), &all_step_ids, &mut issues);
            }
        }
        for (h_idx, hook) in step.hooks.iter().enumerate() {
            validate_hook(hook, &format!("{path}.hooks[{h_idx}]"), &catalog, &all_step_ids, &mut issues);
        }
        let mut allowed_refs = previous.clone();
        for dep in &step.depends_on {
            if dep != &step.id && all_step_ids.contains(dep) {
                allowed_refs.insert(dep.clone());
            }
        }
        match &step.action {
            Action::Native { group, .. } => {
                if let Err(error) = worker_step::native_group(group) {
                    issue(&mut issues, "invalid_native_group", &path, error.to_string());
                }
                summaries.push(json!({"id":step.id,"kind":"native","group":group,"depends_on":step.depends_on,"has_when":step.when.is_some(),"has_loop":step.loop_spec.is_some(),"hooks":step.hooks.len()}));
            }
            Action::Invoke { invocation, .. } => {
                let output_schema = validate_invocation(
                    &catalog,
                    &invocation.operation,
                    &invocation.inputs,
                    &path,
                    &allowed_refs,
                    &output_schemas,
                    &mut issues,
                );
                if !step.id.trim().is_empty() {
                    if let Some(schema) = output_schema {
                        bindable.insert(step.id.clone());
                        output_schemas.insert(step.id.clone(), schema);
                    }
                }
                summaries.push(
                    json!({"id": step.id, "kind": "invoke", "operation": invocation.operation, "depends_on": step.depends_on, "has_when": step.when.is_some(), "has_loop": step.loop_spec.is_some(), "hooks": step.hooks.len()}),
                );
            }
            Action::Live { request, after, if_eligible } => {
                match live_step::validate(request, after.as_deref(), *if_eligible, |id| live_boundaries.get(id).copied())
                    .and_then(|()| {
                        if let Some((field,binding)) = live_step::input_binding(request)? {
                            check_live_binding(field, &binding, &bindable, &output_schemas)?;
                        }
                        Ok(())
                    }) {
                    Ok(()) => {
                        if let Some(receipt) = live_step::receipt(&step.action) {
                            live_boundaries.insert(step.id.clone(), receipt);
                            if let Some((_,schema)) = receipt.output() {
                                bindable.insert(step.id.clone());
                                output_schemas.insert(step.id.clone(), schema.into());
                            }
                        }
                    }
                    Err(error) => issue(
                        &mut issues,
                        "invalid_live_request",
                        &path,
                        error.to_string(),
                    ),
                }
                summaries.push(json!({"id":step.id, "kind":"live", "action":request.get("action"), "after":after,"if_eligible":if_eligible,"depends_on":step.depends_on,"has_when":step.when.is_some(),"has_loop":step.loop_spec.is_some(),"hooks":step.hooks.len()}));
            }
            Action::Worker {
                request: worker, bindings, output_schema, ..
            } => {
                if let Err(error) = worker_step::validate(worker, bindings, output_schema.as_deref()) {
                    issue(
                        &mut issues,
                        "invalid_worker_request",
                        format!("{path}.request.op"),
                        error.to_string(),
                    );
                } else if !worker.is_object() {
                    issue(
                        &mut issues,
                        "invalid_worker_request",
                        format!("{path}.worker"),
                        "worker 请求必须是 JSON object",
                    );
                } else if worker
                    .get("op")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_none_or(str::is_empty)
                {
                    issue(
                        &mut issues,
                        "missing_worker_op",
                        format!("{path}.worker.op"),
                        "worker 请求必须包含非空 op",
                    );
                }
                let mut worker_refs = bindable.clone();
                for dep in &step.depends_on {
                    if dep != &step.id && all_step_ids.contains(dep) {
                        worker_refs.insert(dep.clone());
                    }
                }
                for (field, binding) in bindings {
                    validate_binding(binding, &format!("{path}.bindings.{field}"), &worker_refs, &output_schemas, &mut issues);
                }
                bindable.insert(step.id.clone());
                if let Some(schema) = output_schema {
                    output_schemas.insert(step.id.clone(), schema.clone());
                }
                summaries.push(json!({
                    "id": step.id,
                    "kind": "worker",
                    "worker_op": worker.get("op").and_then(Value::as_str),
                    "depends_on": step.depends_on,
                    "has_when": step.when.is_some(),
                    "has_loop": step.loop_spec.is_some(),
                    "hooks": step.hooks.len(),
                }));
            }
        }
        if !step.id.trim().is_empty() {
            previous.insert(step.id.clone());
        }
    }
    validate_dag_acyclic(&request.steps, &mut issues);
    Ok(json!({
        "valid": issues.is_empty(),
        "id": request.id,
        "goal": request.goal,
        "budget": request.budget,
        "step_count": summaries.len(),
        "steps": summaries,
        "issues": issues,
        "side_effects": "静态验证不执行操作、不创建任务、不写产物",
    }))
}

/// Apply the same schema, prior-step and JSON Pointer checks used by component inputs.
pub(super) fn check_live_binding(
    field: &str,
    binding: &InputValue,
    prior: &BTreeSet<String>,
    schemas: &BTreeMap<String, String>,
) -> Result<(), Fault> {
    let mut issues = Vec::new();
    validate_binding(binding, field, prior, schemas, &mut issues);
    if let Some(message) = issues.first().and_then(|issue| issue["message"].as_str()) {
        return Err(Fault::Usage(message.into()));
    }
    Ok(())
}

fn validate_step_id(
    step: &StepRequest,
    path: &str,
    previous: &BTreeSet<String>,
    issues: &mut Vec<Value>,
) {
    if step.id.trim().is_empty() {
        issue(
            issues,
            "missing_step_id",
            format!("{path}.id"),
            "步骤 id 不能为空",
        );
    } else if previous.contains(&step.id) {
        issue(
            issues,
            "duplicate_step_id",
            format!("{path}.id"),
            format!("步骤 id `{}` 重复", step.id),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_invocation(
    catalog: &atlas_assembly::Catalog,
    operation_id: &str,
    inputs: &BTreeMap<String, InputValue>,
    path: &str,
    previous: &BTreeSet<String>,
    output_schemas: &BTreeMap<String, String>,
    issues: &mut Vec<Value>,
) -> Option<String> {
    let Some(operation) = catalog.operation(operation_id) else {
        issue(
            issues,
            "unknown_operation",
            format!("{path}.invocation.operation"),
            format!("当前 catalog 没有操作 `{operation_id}`"),
        );
        validate_bindings(inputs, path, previous, output_schemas, issues);
        return None;
    };
    let declared = operation
        .inputs
        .iter()
        .map(|port| (port.name.as_str(), port))
        .collect::<BTreeMap<_, _>>();
    for port in &operation.inputs {
        if port.required && !inputs.contains_key(&port.name) {
            issue(
                issues,
                "missing_input",
                format!("{path}.invocation.inputs.{}", port.name),
                format!("操作 `{operation_id}` 缺少必填输入 `{}`", port.name),
            );
        }
    }
    for (name, binding) in inputs {
        let input_path = format!("{path}.invocation.inputs.{name}");
        match declared.get(name.as_str()) {
            None => issue(
                issues,
                "unknown_input",
                input_path,
                format!("操作 `{operation_id}` 没有输入 `{name}`"),
            ),
            Some(port) if port.schema != binding.declared_schema() => issue(
                issues,
                "schema_mismatch",
                input_path,
                format!(
                    "输入 `{name}` 声明 {}，操作要求 {}",
                    binding.declared_schema(),
                    port.schema
                ),
            ),
            Some(_) => {}
        }
    }
    let bound = inputs.keys().cloned().collect::<BTreeSet<_>>();
    if !port_constraints_hold(&operation.constraints, &bound) {
        issue(
            issues,
            "input_constraint",
            format!("{path}.invocation.inputs"),
            format!("操作 `{operation_id}` 的跨输入约束未满足"),
        );
    }
    validate_bindings(inputs, path, previous, output_schemas, issues);
    Some(operation.output.schema.clone())
}

fn validate_bindings(
    inputs: &BTreeMap<String, InputValue>,
    path: &str,
    previous: &BTreeSet<String>,
    output_schemas: &BTreeMap<String, String>,
    issues: &mut Vec<Value>,
) {
    for (name, binding) in inputs {
        validate_binding(
            binding,
            &format!("{path}.invocation.inputs.{name}"),
            previous,
            output_schemas,
            issues,
        );
    }
}

fn validate_binding(
    binding: &InputValue,
    path: &str,
    previous: &BTreeSet<String>,
    output_schemas: &BTreeMap<String, String>,
    issues: &mut Vec<Value>,
) {
    match binding {
        InputValue::Step {
            step,
            pointer,
            schema,
        } => {
            if !previous.contains(step) {
                issue(
                    issues,
                    "unknown_step_reference",
                    path,
                    format!("步骤引用 `{step}` 不存在，或指向尚未执行的后继步骤"),
                );
            } else if pointer.is_empty() {
                if let Some(expected) = output_schemas.get(step) {
                    if expected != schema {
                        issue(
                            issues,
                            "step_schema_mismatch",
                            path,
                            format!("步骤 `{step}` 输出 {expected}，绑定却声明 {schema}"),
                        );
                    }
                }
            }
            validate_pointer(pointer, path, issues);
        }
        InputValue::Extract {
            source, pointer, ..
        } => {
            validate_pointer(pointer, path, issues);
            validate_binding(source, path, previous, output_schemas, issues);
        }
        InputValue::Artifact { object, .. } if object.trim().is_empty() => {
            issue(issues, "missing_artifact", path, "artifact object 不能为空");
        }
        InputValue::Named { name, .. } if name.trim().is_empty() => {
            issue(issues, "missing_binding_name", path, "named 绑定名不能为空");
        }
        InputValue::Inline { value } if value.schema.trim().is_empty() => {
            issue(issues, "missing_schema", path, "inline 值必须声明 schema");
        }
        _ => {}
    }
}

fn validate_pointer(pointer: &str, path: &str, issues: &mut Vec<Value>) {
    if !pointer.is_empty() && !pointer.starts_with('/') {
        issue(
            issues,
            "invalid_json_pointer",
            path,
            format!("JSON Pointer `{pointer}` 必须为空或以 `/` 开头"),
        );
    }
}

fn issue(issues: &mut Vec<Value>, code: &str, path: impl Into<String>, message: impl Into<String>) {
    issues.push(json!({"code": code, "path": path.into(), "message": message.into()}));
}

fn validate_status_name(status: &str, path: &str, issues: &mut Vec<Value>) {
    if !matches!(
        status,
        "ready" | "needs_input" | "needs_component" | "undetermined" | "error" | "interrupted" | "skipped" | "running"
    ) {
        issue(
            issues,
            "invalid_status_filter",
            path,
            format!("未知步骤状态 `{status}`"),
        );
    }
}

fn validate_condition(
    cond: &StepCondition,
    path: &str,
    all_steps: &BTreeSet<String>,
    issues: &mut Vec<Value>,
) {
    match cond {
        StepCondition::Always => {}
        StepCondition::StepStatus { step, status } => {
            if !all_steps.contains(step) {
                issue(issues, "unknown_condition_step", path, format!("条件引用的步骤 `{step}` 不存在"));
            }
            validate_status_name(status, path, issues);
        }
        StepCondition::PointerEquals { step, pointer, .. } => {
            if !all_steps.contains(step) {
                issue(issues, "unknown_condition_step", path, format!("条件引用的步骤 `{step}` 不存在"));
            }
            validate_pointer(pointer, path, issues);
        }
        StepCondition::All { conditions } | StepCondition::Any { conditions } => {
            for (idx, child) in conditions.iter().enumerate() {
                validate_condition(child, &format!("{path}[{idx}]"), all_steps, issues);
            }
        }
        StepCondition::Not { condition } => {
            validate_condition(condition, &format!("{path}.not"), all_steps, issues);
        }
    }
}

fn validate_hook(
    hook: &HookSpec,
    path: &str,
    catalog: &atlas_assembly::Catalog,
    all_steps: &BTreeSet<String>,
    issues: &mut Vec<Value>,
) {
    if let Some(target) = &hook.target {
        if target != "*" && !target.ends_with('*') && !all_steps.contains(target) {
            issue(issues, "unknown_hook_target", path, format!("hook 目标 `{target}` 不存在"));
        }
    }
    if let Some(status) = &hook.match_status {
        validate_status_name(status, path, issues);
    }
    match &hook.action {
        HookAction::EmitTelemetry { channel, .. } => {
            if channel.trim().is_empty() {
                issue(issues, "empty_hook_channel", path, "EmitTelemetry hook 的 channel 不能为空");
            }
        }
        HookAction::Invoke { operation, .. } => {
            if catalog.operation(operation).is_none() {
                issue(issues, "unknown_hook_operation", path, format!("hook 引用的操作 `{operation}` 不在 catalog 中"));
            }
        }
        HookAction::Worker { request, .. } => {
            if request.get("op").and_then(Value::as_str).map(str::trim).is_none_or(str::is_empty) {
                issue(issues, "missing_hook_worker_op", path, "Worker hook 请求必须包含非空 op");
            }
        }
        HookAction::Guard { deny_statuses, .. } => {
            for s in deny_statuses {
                validate_status_name(s, path, issues);
            }
        }
    }
}

fn validate_dag_acyclic(steps: &[StepRequest], issues: &mut Vec<Value>) {
    let mut deps: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for s in steps {
        deps.insert(
            s.id.as_str(),
            s.depends_on.iter().map(String::as_str).collect(),
        );
    }
    let mut state: BTreeMap<&str, u8> = BTreeMap::new(); // 0=unvisited, 1=visiting, 2=done
    fn dfs<'a>(
        node: &'a str,
        deps: &BTreeMap<&'a str, Vec<&'a str>>,
        state: &mut BTreeMap<&'a str, u8>,
    ) -> bool {
        match state.get(node).copied() {
            Some(1) => return true,
            Some(2) => return false,
            _ => {}
        }
        state.insert(node, 1);
        if let Some(children) = deps.get(node) {
            for child in children {
                if deps.contains_key(child) && dfs(child, deps, state) {
                    return true;
                }
            }
        }
        state.insert(node, 2);
        false
    }
    for s in steps {
        if dfs(s.id.as_str(), &deps, &mut state) {
            issue(
                issues,
                "workflow_cycle",
                "steps",
                format!("workflow depends_on 存在循环依赖，涉及步骤 `{}`", s.id),
            );
            break;
        }
    }
}
