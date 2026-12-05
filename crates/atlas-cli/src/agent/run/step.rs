//! 单步执行：一次 invoke / live / native / worker 步骤怎么跑完。

use super::conditions::worker_one_shot;
use super::verdict::step_status;

use super::*;

pub(super) fn task_invoker<'a>(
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

pub(super) fn perform(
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
            let result = invoker.call(invocation, variant.as_deref(), &bound)?;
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
                worker_status: None,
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
                        worker_status: None,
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
                        }, worker_status: None, schema: None, binding: None,
                        error: Some(issue.message.clone()), issues: vec![issue],
                        result: None,
                    }),
                }
            }
            let mut state = if let Some(rejected) = prior.as_ref().filter(|p| {
                *if_eligible && p["cooperation"]["status"] == "rejected"
            }) {
                let status = crate::agent::live::LiveCall::Status { session: rejected["session"].as_str()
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
                worker_status: None,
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
            Ok(Finish { status: StepStatus::Ready, worker_status: None, schema: None, binding: None, issues: vec![], error: None, result: None })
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
                            worker_status: None,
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
            let receipt = worker_step::receipt(&attempt.artifact, output_schema.as_deref())?;
            let binding = receipt.output.as_ref().map(|v| task_invoker(invoker, task, &tasks.root)?.save_output(v)).transpose()?;
            Ok(Finish {
                status: step_status(&receipt),
                worker_status: receipt.status.clone(),
                schema: receipt.output.as_ref().map(|v| v.schema.clone()),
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
