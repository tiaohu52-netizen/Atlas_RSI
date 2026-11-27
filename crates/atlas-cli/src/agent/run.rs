//! Execute the same registered operations and worker protocol as the public CLI.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use atlas_assembly::{AssemblyIssue, InputValue, OperationResult, Resolver};
use serde_json::Value;

use super::hooks::{self, status_label, HookEventKind};
use super::local_host;
use super::task::{
    edit, live_step, now_ms, runtime, try_runner, worker_step, Action, Attempt, StepCondition,
    StepRequest, StepStatus, Task, Tasks,
};
use crate::{component::Invoker, jsonio, Args, Fault};

#[cfg(test)]
mod tests;

fn condition_mentions(cond: &StepCondition, step_id: &str) -> bool {
    match cond {
        StepCondition::Always => false,
        StepCondition::StepStatus { step, .. } | StepCondition::PointerEquals { step, .. } => {
            step == step_id
        }
        StepCondition::All { conditions } | StepCondition::Any { conditions } => {
            conditions.iter().any(|c| condition_mentions(c, step_id))
        }
        StepCondition::Not { condition } => condition_mentions(condition, step_id),
    }
}

fn evaluate_condition(cond: &StepCondition, task: &Task) -> Result<bool, Fault> {
    match cond {
        StepCondition::Always => Ok(true),
        StepCondition::StepStatus { step, status } => {
            let actual = task
                .steps
                .iter()
                .find(|s| s.id == *step)
                .and_then(|s| s.attempts.last())
                .map(|a| status_label(a.status));
            Ok(actual == Some(status.as_str()))
        }
        StepCondition::PointerEquals {
            step,
            pointer,
            equals,
        } => {
            let Some(step_rec) = task.steps.iter().find(|s| s.id == *step) else {
                return Ok(false);
            };
            let Some(last) = step_rec.attempts.last() else {
                return Ok(false);
            };
            if last.status == StepStatus::Skipped || !last.artifact.is_file() {
                return Ok(false);
            }
            let doc = if let Some(typed) = task.ready_output(step)? {
                typed.value
            } else {
                jsonio::read_json(&last.artifact)?
            };
            let selected = if pointer.is_empty() {
                Some(&doc)
            } else {
                doc.pointer(pointer)
            };
            Ok(selected == Some(equals))
        }
        StepCondition::All { conditions } => {
            for child in conditions {
                if !evaluate_condition(child, task)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        StepCondition::Any { conditions } => {
            for child in conditions {
                if evaluate_condition(child, task)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        StepCondition::Not { condition } => Ok(!evaluate_condition(condition, task)?),
    }
}

pub(super) fn execute(
    tasks: &Tasks,
    id: &str,
    selected: Option<&str>,
    once: bool,
    acknowledge: bool,
    resume: bool,
    parallel: usize,
) -> Result<Task, Fault> {
    let dir = tasks.dir(id);
    let _runner =
        try_runner(&dir)?.ok_or_else(|| Fault::Runtime(format!("任务 {id} 已有运行进程")))?;
    let (initial, ()) = edit(&dir, |task| {
        task.interrupt();
        if resume {
            task.requeue_interrupted();
        }
        if let Some(selected) = selected {
            if !task
                .steps
                .iter()
                .any(|step| step.id == selected && step.next.is_some())
            {
                return Err(Fault::Usage(format!("步骤 {selected} 未排入队列")));
            }
        }
        Ok(())
    })?;
    std::env::set_current_dir(&initial.workspace).map_err(|error| {
        Fault::Runtime(format!(
            "进入任务工作目录 {}：{error}",
            initial.workspace.display()
        ))
    })?;
    set_catalog_path(
        crate::catalog::COMPOSITIONS_ENV,
        initial.compositions.as_deref(),
    );
    set_catalog_path("ATLAS_MATH_METHODS", initial.math_methods.as_deref());

    let mut invoker = None;
    let mut worker_session: Option<(BTreeMap<String, String>, crate::worker::WorkerSession)> = None;
    let mut acknowledged = false;
    let mut hook_seq = initial.hook_events_count;
    hooks::dispatch(
        &dir,
        &tasks.root,
        &initial,
        HookEventKind::PreTask,
        None,
        None,
        &[],
        &mut hook_seq,
        &mut invoker,
    )?;

    let final_task = loop {
        let (task, (batch, skipped_ids)) =
            edit(&dir, |task| begin(task, &dir, selected, parallel))?;
        if acknowledge && !acknowledged {
            let mut output = io::stdout().lock();
            writeln!(output, "started")
                .and_then(|()| output.flush())
                .map_err(runtime)?;
            acknowledged = true;
        }
        for skipped_id in &skipped_ids {
            let skipped_hooks = task
                .steps
                .iter()
                .find(|s| s.id == *skipped_id)
                .and_then(|s| s.attempts.last())
                .map(|a| a.request.hooks.as_slice())
                .unwrap_or(&[]);
            hooks::dispatch(
                &dir,
                &tasks.root,
                &task,
                HookEventKind::OnSkipped,
                Some(skipped_id),
                Some(StepStatus::Skipped),
                skipped_hooks,
                &mut hook_seq,
                &mut invoker,
            )?;
        }
        if batch.is_empty() {
            break task;
        }
        for (_, attempt) in &batch {
            hooks::dispatch(
                &dir,
                &tasks.root,
                &task,
                HookEventKind::PreStep,
                Some(&attempt.request.id),
                Some(StepStatus::Running),
                &attempt.request.hooks,
                &mut hook_seq,
                &mut invoker,
            )?;
        }
        let clock = Instant::now();
        let finishes: Vec<Finish> = if batch.len() == 1 {
            let (_, attempt) = &batch[0];
            vec![
                perform(tasks, &task, attempt, &mut invoker, &mut worker_session, true)
                    .unwrap_or_else(Finish::failed),
            ]
        } else {
            let snapshot = &task;
            std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|(_, attempt)| {
                        scope.spawn(move || {
                            let mut thread_invoker = None;
                            let mut thread_session = None;
                            perform(
                                tasks,
                                snapshot,
                                attempt,
                                &mut thread_invoker,
                                &mut thread_session,
                                false,
                            )
                            .unwrap_or_else(Finish::failed)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("step worker thread"))
                    .collect()
            })
        };
        if batch.len() > 1 && task.auto_promote {
            for finish in &finishes {
                if let Some(result) = &finish.result {
                    let promoted = task_invoker(&mut invoker, &task, &tasks.root)?;
                    let _ = promoted.promote_from_result(result)?;
                }
            }
        }
        let mut evolution = task.evolution.clone();
        let mut records = Vec::new();
        for ((index, attempt), mut finish) in batch.iter().zip(finishes) {
            if let Some(cycle) = &mut evolution {
                if let Err(error) = cycle.after_step(attempt, finish.status) {
                    cycle.stopped = Some("receipt_error".into());
                    finish.status = StepStatus::Error;
                    finish.error = Some(error.to_string());
                }
            }
            let post_outcome = hooks::dispatch(
                &dir,
                &tasks.root,
                &task,
                HookEventKind::PostStep,
                Some(&attempt.request.id),
                Some(finish.status),
                &attempt.request.hooks,
                &mut hook_seq,
                &mut invoker,
            )?;
            let status_outcome = hooks::dispatch(
                &dir,
                &tasks.root,
                &task,
                HookEventKind::OnStatus,
                Some(&attempt.request.id),
                Some(finish.status),
                &attempt.request.hooks,
                &mut hook_seq,
                &mut invoker,
            )?;
            if let Some(msg) = post_outcome.guard_violation.or(status_outcome.guard_violation) {
                finish.status = StepStatus::Error;
                finish.error = Some(match finish.error.take() {
                    Some(prev) => format!("{prev}; {msg}"),
                    None => msg,
                });
            }
            if finish.status != StepStatus::Ready {
                hooks::dispatch(
                    &dir,
                    &tasks.root,
                    &task,
                    HookEventKind::OnFailure,
                    Some(&attempt.request.id),
                    Some(finish.status),
                    &attempt.request.hooks,
                    &mut hook_seq,
                    &mut invoker,
                )?;
            }
            records.push((*index, attempt, finish));
        }
        let mut continued_ids: Vec<String> = Vec::new();
        let (task, ()) = edit(&dir, |task| {
            task.evolution = evolution;
            task.hook_events_count = hook_seq;
            for (index, attempt, finish) in &records {
                let record = task.steps[*index]
                    .attempts
                    .last_mut()
                    .expect("runner recorded the attempt before executing it");
                record.status = finish.status;
                record.ended_ms = Some(now_ms());
                record.elapsed_ms = Some(clock.elapsed().as_millis() as u64);
                record.has_output = record.artifact.is_file();
                record.result_schema = finish.schema.clone();
                record.binding = finish.binding.clone();
                record.issues = finish.issues.clone();
                record.error = finish.error.clone();
                if let Some(loop_spec) = &attempt.request.loop_spec {
                    let iters = task.steps[*index].attempts.len() as u32;
                    let done_by_until = match &loop_spec.until {
                        Some(cond) => evaluate_condition(cond, task)?,
                        None => finish.status == StepStatus::Ready,
                    };
                    if !done_by_until
                        && iters < loop_spec.max_iterations
                        && task.used < task.budget
                    {
                        task.steps[*index].next = Some(attempt.request.clone());
                        continued_ids.push(attempt.request.id.clone());
                    }
                }
            }
            Ok(())
        })?;
        for continued_id in &continued_ids {
            let (_, attempt, finish) = records
                .iter()
                .find(|(_, attempt, _)| attempt.request.id == *continued_id)
                .expect("continued step was in this batch");
            hooks::dispatch(
                &dir,
                &tasks.root,
                &task,
                HookEventKind::OnLoopIteration,
                Some(continued_id),
                Some(finish.status),
                &attempt.request.hooks,
                &mut hook_seq,
                &mut invoker,
            )?;
        }
        let finished_ids: Vec<&str> = records
            .iter()
            .map(|(_, attempt, _)| attempt.request.id.as_str())
            .collect();
        let has_fallback_consumer = task.steps.iter().any(|s| {
            s.next.as_ref().is_some_and(|req| {
                finished_ids.iter().any(|id| {
                    req.depends_on.iter().any(|dep| dep == id)
                        || req
                            .when
                            .as_ref()
                            .is_some_and(|w| condition_mentions(w, id))
                })
            })
        });
        let any_progress = records.iter().any(|(_, attempt, finish)| {
            finish.status == StepStatus::Ready
                || attempt.request.continue_on_non_ready
                || continued_ids.contains(&attempt.request.id)
        });
        if once || selected.is_some() || (!any_progress && !has_fallback_consumer) {
            break task;
        }
    };

    hooks::dispatch(
        &dir,
        &tasks.root,
        &final_task,
        HookEventKind::PostTask,
        None,
        None,
        &[],
        &mut hook_seq,
        &mut invoker,
    )?;
    if hook_seq != final_task.hook_events_count {
        let (persisted, ()) = edit(&dir, |task| {
            task.hook_events_count = hook_seq;
            Ok(())
        })?;
        return Ok(persisted);
    }
    Ok(final_task)
}

fn set_catalog_path(key: &str, value: Option<&Path>) {
    match value {
        Some(path) => std::env::set_var(key, path),
        None => std::env::remove_var(key),
    }
}

fn step_is_terminal(task: &Task, id: &str) -> bool {
    task.steps.iter().find(|s| s.id == id).is_some_and(|s| {
        s.next.is_none()
            && s.attempts
                .last()
                .is_some_and(|a| a.status != StepStatus::Running)
    })
}

type BeginResult = (Vec<(usize, Attempt)>, Vec<String>);

fn worker_one_shot(request: &Value) -> bool {
    request.get("op").and_then(Value::as_str) == Some("command")
        || request.get("backend").is_some()
        || request.get("quantity").is_some()
}

fn serial_only(task: &Task, request: &StepRequest) -> bool {
    if task.evolution.is_some() || request.loop_spec.is_some() {
        return true;
    }
    match &request.action {
        Action::Live { .. } => true,
        Action::Worker {
            request: worker_request,
            ..
        } => !worker_one_shot(worker_request),
        _ => false,
    }
}

fn begin(
    task: &mut Task,
    dir: &Path,
    selected: Option<&str>,
    parallel: usize,
) -> Result<BeginResult, Fault> {
    if let Some(cycle) = &task.evolution {
        if cycle.stopped.is_some() {
            return Ok((Vec::new(), Vec::new()));
        }
        if selected.is_some()
            && task
                .steps
                .iter()
                .find(|s| s.next.is_some())
                .map(|s| s.id.as_str())
                != selected
        {
            return Err(Fault::Usage("进化任务须按预先登记的轮次执行".into()));
        }
    }
    if task.paused || task.used >= task.budget {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut skipped_ids = Vec::new();
    let mut batch: Vec<(usize, Attempt)> = Vec::new();
    loop {
        let Some(index) = task.steps.iter().position(|step| {
            let Some(req) = step.next.as_ref() else {
                return false;
            };
            if !selected.map_or(true, |id| id == step.id) {
                return false;
            }
            req.depends_on.iter().all(|dep| step_is_terminal(task, dep))
        }) else {
            return Ok((batch, skipped_ids));
        };

        let when_cond = task.steps[index]
            .next
            .as_ref()
            .and_then(|r| r.when.clone());
        if let Some(cond) = when_cond {
            if !evaluate_condition(&cond, task)? {
                let req = task.steps[index]
                    .next
                    .take()
                    .expect("selected step has queued request");
                let skipped_id = req.id.clone();
                let num = task.steps[index].attempts.len() as u64 + 1;
                let ts = now_ms();
                task.steps[index].attempts.push(Attempt {
                    number: num,
                    request: req,
                    started_ms: ts,
                    ended_ms: Some(ts),
                    elapsed_ms: Some(0),
                    status: StepStatus::Skipped,
                    artifact: dir.join("attempts").join(format!("skipped-{skipped_id}")),
                    stderr: None,
                    result_schema: None,
                    binding: None,
                    has_output: false,
                    issues: Vec::new(),
                    error: Some("when condition evaluated to false".into()),
                });
                skipped_ids.push(skipped_id);
                if selected.is_some() {
                    return Ok((batch, skipped_ids));
                }
                continue;
            }
        }

        if serial_only(task, task.steps[index].next.as_ref().expect("ready step"))
            && !batch.is_empty()
        {
            return Ok((batch, skipped_ids));
        }
        let request = task.steps[index]
            .next
            .take()
            .expect("the selected step has a queued request");
        let alone = serial_only(task, &request);
        task.used += 1;
        let output = dir.join("attempts").join(task.used.to_string());
        let (artifact, stderr) = match &request.action {
            Action::Invoke { .. } | Action::Live { .. } => (output.join("result.json"), None),
            Action::Native { .. } => (output.join("stdout"), Some(output.join("stderr"))),
            Action::Worker { .. } => (
                output.join("worker.ndjson"),
                Some(output.join("worker.log")),
            ),
        };
        let attempt = Attempt {
            number: task.used,
            request,
            started_ms: now_ms(),
            ended_ms: None,
            elapsed_ms: None,
            status: StepStatus::Running,
            artifact,
            stderr,
            result_schema: None,
            binding: None,
            has_output: false,
            issues: Vec::new(),
            error: None,
        };
        task.steps[index].attempts.push(attempt.clone());
        batch.push((index, attempt));
        if alone || batch.len() >= parallel.max(1) || selected.is_some() {
            return Ok((batch, skipped_ids));
        }
    }
}

struct Finish {
    status: StepStatus,
    schema: Option<String>,
    binding: Option<InputValue>,
    issues: Vec<AssemblyIssue>,
    error: Option<String>,
    result: Option<OperationResult>,
}

impl Finish {
    fn failed(error: Fault) -> Self {
        Finish {
            status: StepStatus::Error,
            schema: None,
            binding: None,
            issues: Vec::new(),
            error: Some(error.to_string()),
            result: None,
        }
    }
}

fn task_invoker<'a>(
    invoker: &'a mut Option<Invoker>,
    task: &Task,
    task_root: &Path,
) -> Result<&'a mut Invoker, Fault> {
    if invoker.is_none() {
        *invoker = Some(Invoker::open_with_task_root(
            Some(&task.store),
            None,
            Some(task_root),
        )?);
    }
    Ok(invoker.as_mut().expect("task catalog opened"))
}

fn perform(
    tasks: &Tasks,
    task: &Task,
    attempt: &Attempt,
    invoker: &mut Option<Invoker>,
    worker_session: &mut Option<(BTreeMap<String, String>, crate::worker::WorkerSession)>,
    promote: bool,
) -> Result<Finish, Fault> {
    match &attempt.request.action {
        Action::Invoke {
            invocation,
            variant,
        } => {
            let bound = prior_outputs(task, invocation.inputs.values(), &attempt.request.id)?;
            let invoker = task_invoker(invoker, task, &tasks.root)?;
            let result = invoker.call(invocation, variant.as_deref(), &bound);
            if task.auto_promote && promote {
                let _ = invoker.promote_from_result(&result)?;
            }
            jsonio::write_json(&attempt.artifact, &result)?;
            let binding = result
                .output
                .as_ref()
                .map(|value| invoker.save_output(value))
                .transpose()?;
            Ok(Finish {
                status: result.status.into(),
                schema: result.output.as_ref().map(|output| output.schema.clone()),
                binding,
                issues: result.issues.clone(),
                error: None,
                result: Some(result),
            })
        }
        Action::Live { request, after, if_eligible } => {
            let prior = if let Some(id) = after {
                let Some(state) = live_step::observed_before(task, &attempt.request.id, id)? else {
                    return Ok(Finish {
                        status: StepStatus::NeedsInput,
                        schema: None,
                        binding: None,
                        issues: Vec::new(),
                        error: Some(format!("缺少前序在线步骤 {id} 的成功回执")),
                        result: None,
                    });
                };
                Some(state)
            } else {
                None
            };
            let mut request = std::borrow::Cow::Borrowed(request);
            if let Some((field,binding)) = live_step::input_binding(&request)? {
                let completed = prior_outputs(task, std::iter::once(&binding), &attempt.request.id)?;
                let globals = BTreeMap::new();
                let store = atlas_store::Store::open(&task.store).map_err(runtime)?;
                let resolver = Resolver::new(Some(&store), &globals, &completed);
                match resolver.resolve_named(field, &binding) {
                    Ok(result) => request.to_mut()[field] = result.value,
                    Err(issue) => return Ok(Finish {
                        status: match issue.code.as_str() {
                            "unresolved_binding" | "missing_input" | "missing_artifact" | "needs_store" => StepStatus::NeedsInput,
                            _ => StepStatus::Error,
                        }, schema: None, binding: None,
                        error: Some(issue.message.clone()), issues: vec![issue],
                        result: None,
                    }),
                }
            }
            let mut state = if let Some(rejected) = prior.as_ref().filter(|p| {
                *if_eligible && p["cooperation"]["status"] == "rejected"
            }) {
                let status = super::live::LiveCall::Status { session: rejected["session"].as_str()
                    .ok_or_else(|| Fault::Runtime("试算回执缺少会话身份".into()))?.to_owned() };
                live_step::skipped_adoption(&request, rejected, local_host::call(&tasks.root, &status)?)?
            } else {
                let call = live_step::bind(&request, prior.as_ref())?;
                local_host::call(&tasks.root, &call)?
            };
            jsonio::write_json(&attempt.artifact, &state).map_err(|error| {
                Fault::Runtime(format!("在线操作已执行，保存回执失败：{error}"))
            })?;
            let (schema, binding) = if let Some(output) = live_step::take_output(&attempt.request.action, &mut state)? {
                let binding = task_invoker(invoker, task, &tasks.root)?.save_output(&output)?;
                (Some(output.schema), Some(binding))
            } else { (None, None) };
            Ok(Finish {
                status: StepStatus::Ready,
                schema,
                binding,
                issues: Vec::new(),
                error: None,
                result: None,
            })
        }
        Action::Native { group, args } => {
            worker_step::native_group(group)?;
            fs::create_dir_all(attempt.artifact.parent().expect("attempt directory")).map_err(runtime)?;
            let status = Command::new(crate::worker::running_atlas().map_err(runtime)?)
                .arg(group).args(args).current_dir(&task.workspace).env("ATLAS_STORE", &task.store)
                .stdin(Stdio::null()).stdout(File::create(&attempt.artifact).map_err(runtime)?)
                .stderr(File::create(attempt.stderr.as_ref().expect("native stderr")).map_err(runtime)?)
                .status().map_err(runtime)?;
            if !status.success() { return Err(Fault::Runtime(format!("atlas {group} 退出状态 {status}"))); }
            Ok(Finish { status: StepStatus::Ready, schema: None, binding: None, issues: vec![], error: None, result: None })
        }
        Action::Worker { request, options, bindings, output_schema } => {
            worker_step::validate(request, bindings, output_schema.as_deref())?;
            let mut request = std::borrow::Cow::Borrowed(request);
            if !bindings.is_empty() {
                let completed = prior_outputs(task, bindings.values(), &attempt.request.id)?;
                let globals = BTreeMap::new();
                let store = atlas_store::Store::open(&task.store).map_err(runtime)?;
                let resolver = Resolver::new(Some(&store), &globals, &completed);
                for (field, binding) in bindings {
                    match resolver.resolve_named(field, binding) {
                        Ok(value) => request.to_mut()[field] = value.value,
                        Err(issue) => return Ok(Finish {
                            status: match issue.code.as_str() {
                                "unresolved_binding" | "missing_input" | "missing_artifact" | "needs_store" => StepStatus::NeedsInput,
                                _ => StepStatus::Error,
                            },
                            schema: None, binding: None, error: Some(issue.message.clone()), issues: vec![issue],
                            result: None,
                        }),
                    }
                }
            }
            fs::create_dir_all(attempt.artifact.parent().expect("attempt directory"))
                .map_err(runtime)?;
            let output = File::create(&attempt.artifact).map_err(runtime)?;
            let stderr_path = attempt.stderr.as_ref().expect("worker log path");
            let one_shot = worker_one_shot(&request);
            if one_shot {
                let stderr = File::create(stderr_path).map_err(runtime)?;
                let args = Args {
                    positional: Vec::new(),
                    flags: options.clone(),
                    switches: Vec::new(),
                };
                if let Some(code) = crate::worker::execute_in(&args, &request, output, Stdio::from(stderr), Some(&tasks.root))?
                {
                    return Err(Fault::Runtime(format!("worker 命令退出码 {code}")));
                }
            } else {
                let _ = fs::write(
                    stderr_path,
                    format!("resident session log: {}\n", tasks.dir(&task.id).join("worker-session.log").display()),
                );
                let needs_new = worker_session
                    .as_ref()
                    .is_none_or(|(cached_opts, _)| cached_opts != options);
                if needs_new {
                    *worker_session = Some((
                        options.clone(),
                        crate::worker::WorkerSession::new(
                            options.clone(),
                            Some(task.store.clone()),
                            Some(tasks.root.clone()),
                            Some(tasks.dir(&task.id).join("worker-session.log")),
                        ),
                    ));
                }
                let (_, session) = worker_session.as_ref().expect("worker session initialized");
                let outcome = session.call_to(&request, output, Some(&tasks.root))?;
                if let Some(code) = outcome.command_exit {
                    return Err(Fault::Runtime(format!("worker 命令退出码 {code}")));
                }
            }
            let output = worker_step::output(&attempt.artifact, output_schema.as_deref())?;
            let binding = output.as_ref().map(|v| task_invoker(invoker, task, &tasks.root)?.save_output(v)).transpose()?;
            Ok(Finish {
                status: StepStatus::Ready,
                schema: output.map(|v| v.schema),
                binding,
                issues: Vec::new(),
                error: None,
                result: None,
            })
        }
    }
}

fn prior_outputs<'a>(
    task: &Task,
    bindings: impl IntoIterator<Item = &'a InputValue>,
    current: &str,
) -> Result<BTreeMap<String, atlas_assembly::TypedValue>, Fault> {
    fn collect<'a>(binding: &'a InputValue, names: &mut BTreeSet<&'a str>) {
        match binding {
            InputValue::Named { name, .. } | InputValue::Step { step: name, .. } => {
                names.insert(name);
            }
            InputValue::Extract { source, .. } => collect(source, names),
            _ => {}
        }
    }
    let mut names = BTreeSet::new();
    for binding in bindings {
        collect(binding, &mut names);
    }
    let mut outputs = BTreeMap::new();
    for name in names {
        if name == current {
            continue;
        }
        if let Some(output) = task.ready_output(name)? {
            outputs.insert(name.to_owned(), output);
        }
    }
    Ok(outputs)
}

pub(super) fn background(
    tasks: &Tasks,
    id: &str,
    selected: Option<&str>,
    once: bool,
    resume: bool,
    parallel: usize,
) -> Result<Task, Fault> {
    tasks.show(id)?;
    let log = tasks.dir(id).join("runner.log");
    let stderr = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .map_err(runtime)?;
    let mut command = Command::new(crate::worker::running_atlas().map_err(runtime)?);
    command
        .args(["agent", "_run", "--root"])
        .arg(&tasks.root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr));
    if let Some(step) = selected {
        command.args(["--step", step]);
    }
    if once {
        command.arg("--next");
    }
    if resume {
        command.arg("--resume");
    }
    if parallel > 1 {
        command.args(["--parallel", &parallel.to_string()]);
    }
    command.args(["--", id]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().map_err(runtime)?;
    let mut reply = String::new();
    BufReader::new(child.stdout.take().expect("runner stdout pipe"))
        .read_line(&mut reply)
        .map_err(runtime)?;
    if reply.trim_end() != "started" {
        let exit = child.wait().map_err(runtime)?;
        return Err(Fault::Runtime(format!(
            "任务 {id} 的后台进程启动失败（{exit}），见 {}",
            log.display()
        )));
    }
    tasks.show(id)
}
