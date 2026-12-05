//! Gap rows: why there is no reading, and what would close it.
//!
//! A gap row never carries a number: there is no reading, so there is no
//! number. Every row names its source, the reason and the next edge that would
//! close it. A source that cannot be read becomes one `source=host` row
//! instead of a failed response.
//!
//! The vocabulary of the rows is the component's, not this module's: the
//! component owns the gap contract, so the host never writes a row outside it.

use atlas_assembly::web_components::{GAP_SOURCES, GAP_STATUSES, SCHEMA_WEB_GAP};
use serde::Serialize;
use serde_json::Value;

use super::super::live::LiveRuntime;
use super::super::task::{worker_step, Action, Attempt, StepStatus, Task, Tasks};
use super::super::telemetry::Cursor;
use super::handcalc;
use super::project;

/// One gap row.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Gap {
    /// Contract id of the row.
    pub schema: &'static str,
    /// Which source the gap came from.
    pub source: String,
    /// What the gap is about.
    pub subject: String,
    /// The honest status of the gap.
    pub status: String,
    /// Why there is no reading.
    pub reason: String,
    /// What would close the gap.
    pub next_edge: Option<String>,
    /// The route that closes the gap, when there is one.
    pub route: Option<String>,
    /// The evidence reference, when there is one.
    pub evidence_ref: Option<String>,
}

impl Gap {
    /// One gap row.
    ///
    /// The source and the status stay inside the component's vocabulary: a row
    /// the component would reject is not written. An unknown status word is
    /// kept in the reason text, because hiding it would lose the reason.
    pub(crate) fn new(
        source: &str,
        subject: impl Into<String>,
        status: &str,
        reason: impl Into<String>,
        next_edge: Option<String>,
        route: Option<String>,
    ) -> Gap {
        let mut reason = reason.into();
        let source = if GAP_SOURCES.contains(&source) {
            source.to_string()
        } else {
            reason.push_str(&format!("（来源词 {source} 不在组件词表里，按 host 记账）"));
            "host".to_string()
        };
        let status = if GAP_STATUSES.contains(&status) {
            status.to_string()
        } else {
            reason.push_str(&format!("（状态词 {status} 不在组件词表里，按 error 记账）"));
            "error".to_string()
        };
        Gap {
            schema: SCHEMA_WEB_GAP,
            source,
            subject: subject.into(),
            status,
            reason,
            next_edge,
            route,
            evidence_ref: None,
        }
    }

    /// A gap in the host itself.
    pub(crate) fn host(reason: impl Into<String>) -> Gap {
        Gap::new(
            "host",
            "宿主",
            "error",
            reason,
            Some("修好这个来源后再读一次面板".into()),
            None,
        )
    }
}

/// Every gap this host knows about.
pub(crate) fn collect(tasks: &Tasks, live: &LiveRuntime) -> Vec<Gap> {
    let store = handcalc::store();
    collect_with(tasks, live, store.as_ref())
}

/// Every gap this host knows about, with an explicit hand-calc store.
pub(crate) fn collect_with(
    tasks: &Tasks,
    live: &LiveRuntime,
    store: Option<&atlas_handcalc::HandcalcStore>,
) -> Vec<Gap> {
    let mut gaps = Vec::new();
    match tasks.list() {
        Ok(list) => {
            for task in list {
                task_gaps(&task, &mut gaps);
            }
        }
        Err(error) => gaps.push(Gap::host(format!("任务目录不可读：{error}"))),
    }
    live_gaps(live, &mut gaps);
    gaps.extend(handcalc::gaps(store));
    gaps
}

/// The gaps of one task: its own state and the state of its steps.
fn task_gaps(task: &Task, gaps: &mut Vec<Gap>) {
    // The declared fields of the task panel are projected out of the record:
    // a field the record does not carry becomes a gap row, never a zero.
    let summary = serde_json::to_value(task.summary()).unwrap_or(Value::Null);
    let (_fields, missing) = project::project_fields(
        &summary,
        "task",
        &task.id,
        &[
            ("id", "id", "L1"),
            ("goal", "goal", "L1"),
            ("status", "status", "L1"),
            ("used", "used", "L1"),
            ("budget", "budget", "L1"),
            ("steps", "steps", "L1"),
        ],
    );
    gaps.extend(missing);
    if task.status() == "budget_exhausted" {
        gaps.push(Gap::new(
            "task",
            task.id.clone(),
            "budget_exhausted",
            "任务预算已用尽：还有步骤没有执行",
            Some("提高预算后把剩余步骤重新排入".into()),
            None,
        ));
    }
    for step in &task.steps {
        let Some(attempt) = step.attempts.last() else {
            continue;
        };
        let subject = format!("{} / {}", task.id, step.id);
        if let Some(status) = step_gap_status(attempt.status) {
            let next_edge = attempt
                .issues
                .first()
                .map(|issue| issue.unlock.clone())
                .filter(|unlock| !unlock.trim().is_empty());
            gaps.push(Gap::new(
                "step",
                subject.clone(),
                status,
                attempt_reason(attempt),
                next_edge,
                route_of(attempt),
            ));
        }
        if attempt.status == StepStatus::Ready {
            attempt_gaps(&subject, attempt, gaps);
        }
    }
}

/// The gap status a step status stands for. `ok` is never one of them.
fn step_gap_status(status: StepStatus) -> Option<&'static str> {
    match status {
        StepStatus::NeedsComponent => Some("needs_backend"),
        StepStatus::NeedsInput => Some("missing"),
        StepStatus::Undetermined => Some("undetermined"),
        StepStatus::Error => Some("error"),
        StepStatus::Interrupted => Some("missing"),
        StepStatus::Ready | StepStatus::Running | StepStatus::Skipped => None,
    }
}

/// Why this attempt has no reading.
fn attempt_reason(attempt: &Attempt) -> String {
    if let Some(error) = &attempt.error {
        return error.clone();
    }
    if let Some(issue) = attempt.issues.first() {
        return issue.message.clone();
    }
    if let Some(status) = &attempt.worker_status {
        return format!("worker 回执声明的收尾状态是 {status}");
    }
    match attempt.status {
        StepStatus::NeedsComponent => "这一步需要的组件或后端没有注册".into(),
        StepStatus::NeedsInput => "这一步缺少必需的输入".into(),
        StepStatus::Undetermined => "这一步跑完了但没有读数：状态未裁定".into(),
        StepStatus::Error => "这一步执行失败".into(),
        StepStatus::Interrupted => "这一步被中断，没有产出读数".into(),
        _ => "这一步没有读数".into(),
    }
}

/// The route that would close this attempt's gap.
fn route_of(attempt: &Attempt) -> Option<String> {
    match &attempt.request.action {
        Action::Invoke { invocation, .. } => Some(format!("invoke:{}", invocation.operation)),
        Action::Worker { request, .. } => request
            .get("op")
            .and_then(Value::as_str)
            .map(|operation| format!("worker:{operation}")),
        Action::Native { group, .. } => Some(format!("atlas.{group}")),
        Action::Live { .. } => Some("live".into()),
    }
}

/// The gaps of one attempt, read from its receipt.
fn attempt_gaps(subject: &str, attempt: &Attempt, gaps: &mut Vec<Gap>) {
    if !matches!(&attempt.request.action, Action::Worker { .. }) {
        return;
    }
    if !attempt.has_output {
        gaps.push(Gap::new(
            "attempt",
            subject,
            "missing",
            "这次执行没有留下回执文件",
            Some("重新执行这一步并确认回执落盘".into()),
            route_of(attempt),
        ));
        return;
    }
    let receipt = match worker_step::receipt(&attempt.artifact, None) {
        Ok(receipt) => receipt,
        Err(error) => {
            gaps.push(Gap::new(
                "attempt",
                subject,
                "error",
                format!("回执不可读：{error}"),
                Some("检查这次执行的产物文件是否完整".into()),
                route_of(attempt),
            ));
            return;
        }
    };
    if let Some(status) = receipt.status.as_deref() {
        let gap_status = match status {
            "needs_backend" => Some("needs_backend"),
            "undetermined" => Some("undetermined"),
            _ => None,
        };
        if let Some(gap_status) = gap_status {
            if !already_encoded(attempt.status) {
                gaps.push(Gap::new(
                    "attempt",
                    subject,
                    gap_status,
                    format!("worker 回执声明的收尾状态是 {status}"),
                    Some("按回执里的 unlock 补齐之后再跑一次".into()),
                    route_of(attempt),
                ));
            }
        }
    }
    if receipt.n_forward == Some(0) {
        gaps.push(Gap::new(
            "attempt",
            subject,
            "missing",
            "这次执行没有真实前向（n_forward = 0）：产物不得当作读数",
            Some("重新执行需要真实前向的步骤".into()),
            route_of(attempt),
        ));
    }
}

/// Whether the step status already says this.
fn already_encoded(status: StepStatus) -> bool {
    matches!(status, StepStatus::NeedsComponent | StepStatus::Undetermined)
}

/// The gaps the live feed declares.
fn live_gaps(live: &LiveRuntime, gaps: &mut Vec<Gap>) {
    let cursor = Cursor {
        stream: None,
        after: 0,
        wait_ms: 0,
    };
    let batch = live.feed.read(&cursor);
    if let Some(error) = batch.recording_error {
        gaps.push(Gap::new(
            "live",
            "动态时间线",
            "error",
            format!("事件记录失败：{error}"),
            Some("重新开一个会话并检查记录目录是否可写".into()),
            None,
        ));
    }
    if batch.lost {
        gaps.push(Gap::new(
            "live",
            "动态时间线",
            "missing",
            "请求的前驱已经不在事件缓冲区里：丢掉的帧不会被补齐",
            Some("从当前游标重新开始读".into()),
            None,
        ));
    }
    for frame in &batch.events {
        if let Some(narration) = &frame.narration {
            let status = match narration.status.as_str() {
                "needs_backend" => Some("needs_backend"),
                "undetermined" => Some("undetermined"),
                _ => None,
            };
            if let Some(status) = status {
                gaps.push(Gap::new(
                    "live",
                    narration.subject.clone(),
                    status,
                    format!(
                        "转述卡声明的状态是 {}：没有可展示的读数",
                        narration.status.as_str()
                    ),
                    narration.next.clone(),
                    None,
                ));
            }
        }
        if let Some(note) = &frame.layer_note {
            gaps.push(Gap::new(
                "live",
                format!("帧 #{} 的层观测", frame.seq),
                "missing",
                note.clone(),
                Some("补齐可复算的激活矩后重跑这一步".into()),
                None,
            ));
        }
    }
}
