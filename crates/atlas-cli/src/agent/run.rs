//! Execute the same registered operations and worker protocol as the public CLI.
//!
//! 根只留执行循环与后台启动；条件判定、批次选择、步骤判决与单步执行各自成文件。

mod batch;
mod conditions;
mod step;
mod verdict;

use batch::{begin, set_catalog_path};
use conditions::{condition_mentions, evaluate_condition};
use step::{perform, task_invoker};
use verdict::{undecided_summary, Finish};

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
                record.worker_status = finish.worker_status.clone();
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
    let final_task = if hook_seq != final_task.hook_events_count {
        let (persisted, ()) = edit(&dir, |task| {
            task.hook_events_count = hook_seq;
            Ok(())
        })?;
        persisted
    } else {
        final_task
    };
    // 判决：未裁定 / 缺后端的步骤不是完成，退出码必须说真话。
    if !final_task.undecided_steps().is_empty() {
        return Err(Fault::Runtime(format!(
            "任务 {id} 未产出读数：{}；用 atlas agent show {id} 看执行记录",
            undecided_summary(&final_task)
        )));
    }
    Ok(final_task)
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
    let task = tasks.show(id)?;
    // 后台执行器按同一口径判决（收尾时未裁定就退出非 0）。
    // 若任务在返回前已经收尾且未裁定，把判决带给调用方，不许只报「已启动」。
    if !task.undecided_steps().is_empty() {
        return Err(Fault::Runtime(format!(
            "任务 {id} 未产出读数：{}",
            undecided_summary(&task)
        )));
    }
    Ok(task)
}
