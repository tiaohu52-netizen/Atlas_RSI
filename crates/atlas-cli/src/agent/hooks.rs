//! Lifecycle hooks for Atlas agent workflows (`pre_task`, `post_task`, `pre_step`,
//! `post_step`, `on_status`, `on_failure`, `on_skipped`, `on_loop_iteration`).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use atlas_assembly::{InputValue, Invocation, ResultStatus};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::task::{now_ms, runtime, StepStatus, Task};
use crate::{component::Invoker, Args, Fault};

pub(super) const SCHEMA_HOOK_EVENT: &str = "atlas.agent_hook_event/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(super) enum HookEventKind {
    PreTask,
    PostTask,
    PreStep,
    PostStep,
    OnStatus,
    OnFailure,
    OnSkipped,
    OnLoopIteration,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum HookAction {
    EmitTelemetry {
        channel: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
    },
    Invoke {
        operation: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        inputs: BTreeMap<String, InputValue>,
    },
    Worker {
        request: Value,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        options: BTreeMap<String, String>,
    },
    Guard {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        deny_statuses: Vec<String>,
        #[serde(default)]
        require_ready: bool,
    },
}

impl HookAction {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::EmitTelemetry { .. } => "emit_telemetry",
            Self::Invoke { .. } => "invoke",
            Self::Worker { .. } => "worker",
            Self::Guard { .. } => "guard",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub(super) struct HookSpec {
    pub event: HookEventKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_status: Option<String>,
    pub action: HookAction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct HookRecord {
    pub schema: String,
    pub seq: u64,
    pub timestamp_ms: u64,
    pub task_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_id: Option<String>,
    pub event: HookEventKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    pub action_kind: String,
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Value>,
}

pub(super) fn status_label(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Running => "running",
        StepStatus::Ready => "ready",
        StepStatus::NeedsInput => "needs_input",
        StepStatus::NeedsComponent => "needs_component",
        StepStatus::Undetermined => "undetermined",
        StepStatus::Error => "error",
        StepStatus::Interrupted => "interrupted",
        StepStatus::Skipped => "skipped",
    }
}

fn target_matches(filter: Option<&str>, step_id: Option<&str>) -> bool {
    match filter {
        None | Some("*") => true,
        Some(pattern) => match step_id {
            None => false,
            Some(actual) => {
                if let Some(prefix) = pattern.strip_suffix('*') {
                    actual.starts_with(prefix)
                } else {
                    actual == pattern
                }
            }
        },
    }
}

fn append_record(task_dir: &Path, record: &HookRecord) -> Result<(), Fault> {
    fs::create_dir_all(task_dir).map_err(runtime)?;
    let log_path = task_dir.join("hooks.ndjson");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(runtime)?;
    let line = serde_json::to_string(record).map_err(runtime)?;
    writeln!(file, "{line}").map_err(runtime)?;
    Ok(())
}

pub(super) struct HookRunOutcome {
    pub guard_violation: Option<String>,
}

pub(super) fn dispatch(
    task_dir: &Path,
    task_root: &Path,
    task: &Task,
    event: HookEventKind,
    step_id: Option<&str>,
    status: Option<StepStatus>,
    step_hooks: &[HookSpec],
    seq_counter: &mut u64,
    invoker: &mut Option<Invoker>,
) -> Result<HookRunOutcome, Fault> {
    let status_str = status.map(status_label);
    let mut guard_violation = None;

    let matching = task
        .hooks
        .iter()
        .filter(|spec| target_matches(spec.target.as_deref(), step_id))
        .chain(step_hooks.iter());

    for spec in matching {
        if spec.event != event {
            continue;
        }
        if let Some(expected_status) = spec.match_status.as_deref() {
            if status_str != Some(expected_status) {
                continue;
            }
        }
        *seq_counter += 1;
        let (outcome, detail, violation) = match &spec.action {
            HookAction::EmitTelemetry { channel, tag } => (
                "ok".to_string(),
                Some(json!({
                    "channel": channel,
                    "tag": tag,
                    "task_used": task.used,
                    "task_budget": task.budget,
                })),
                None,
            ),
            HookAction::Guard {
                deny_statuses,
                require_ready,
            } => {
                let current = status_str.unwrap_or("unknown");
                if *require_ready && current != "ready" {
                    let msg = format!("hook guard rejected non-ready status `{current}`");
                    ("rejected".to_string(), Some(json!({"reason": msg})), Some(msg))
                } else if deny_statuses.iter().any(|denied| denied == current) {
                    let msg = format!("hook guard denied status `{current}`");
                    ("rejected".to_string(), Some(json!({"reason": msg})), Some(msg))
                } else {
                    ("ok".to_string(), Some(json!({"checked_status": current})), None)
                }
            }
            HookAction::Invoke { operation, inputs } => {
                if invoker.is_none() {
                    *invoker = Some(Invoker::open_with_task_root(
                        Some(&task.store),
                        None,
                        Some(task_root),
                    )?);
                }
                let inv = invoker.as_mut().expect("hook invoker opened");
                let invocation = Invocation {
                    id: None,
                    operation: operation.clone(),
                    inputs: inputs.clone(),
                };
                let res = inv.call(&invocation, None, &BTreeMap::new())?;
                let ok_str = if res.status == ResultStatus::Ready {
                    "ok"
                } else {
                    "non_ready"
                };
                (
                    ok_str.to_string(),
                    Some(json!({"operation": operation, "status": res.status, "issues": res.issues})),
                    None,
                )
            }
            HookAction::Worker { request, options } => {
                let mut buf = Vec::new();
                let args = Args {
                    positional: Vec::new(),
                    flags: options.clone(),
                    switches: Vec::new(),
                };
                let exit = crate::worker::execute_in(
                    &args,
                    request,
                    &mut buf,
                    std::process::Stdio::null(),
                    Some(task_root),
                )?;
                let op_name = request.get("op").and_then(Value::as_str).unwrap_or("worker");
                let out_str = if exit.is_none() { "ok" } else { "error" };
                (
                    out_str.to_string(),
                    Some(json!({"op": op_name, "exit_code": exit})),
                    None,
                )
            }
        };

        let record = HookRecord {
            schema: SCHEMA_HOOK_EVENT.into(),
            seq: *seq_counter,
            timestamp_ms: now_ms(),
            task_id: task.id.clone(),
            step_id: step_id.map(str::to_string),
            event,
            status: status_str.map(str::to_string),
            action_kind: spec.action.kind_name().to_string(),
            outcome,
            detail,
        };
        append_record(task_dir, &record)?;
        if guard_violation.is_none() {
            guard_violation = violation;
        }
    }

    Ok(HookRunOutcome {
        guard_violation,
    })
}
