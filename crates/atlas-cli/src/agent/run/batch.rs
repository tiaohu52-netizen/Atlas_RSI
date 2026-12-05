//! 批次选择：这一轮先跑哪几步。

use super::conditions::{serial_only, step_is_terminal};

use super::*;

pub(super) fn set_catalog_path(key: &str, value: Option<&Path>) {
    match value {
        Some(path) => std::env::set_var(key, path),
        None => std::env::remove_var(key),
    }
}

pub(super) type BeginResult = (Vec<(usize, Attempt)>, Vec<String>);

pub(super) fn begin(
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
                    worker_status: None,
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
            worker_status: None,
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
