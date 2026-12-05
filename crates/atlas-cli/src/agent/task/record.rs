//! 步骤记录：步骤、尝试、状态、任务本身与它的视图。

use crate::agent::{evolution, hooks, validate};

use super::*;

#[derive(Serialize, Deserialize)]
pub(in crate::agent) struct Step {
    pub id: String,
    pub next: Option<StepRequest>,
    pub attempts: Vec<Attempt>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(in crate::agent) struct Attempt {
    pub number: u64,
    pub request: StepRequest,
    pub started_ms: u64,
    pub ended_ms: Option<u64>,
    pub elapsed_ms: Option<u64>,
    pub status: StepStatus,
    pub artifact: PathBuf,
    pub stderr: Option<PathBuf>,
    pub result_schema: Option<String>,
    #[serde(default)]
    pub binding: Option<InputValue>,
    #[serde(default)]
    pub has_output: bool,
    /// worker 回执声明的收尾状态（原词）：核对「没测出来」是哪一种没测出来。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_status: Option<String>,
    pub issues: Vec<AssemblyIssue>,
    pub error: Option<String>,
}

impl Attempt {
    pub fn value(&self) -> Result<Value, Fault> {
        let missing = || {
            Fault::Runtime(format!(
                "步骤 {} 的这次执行没有可导出的值（状态 {}）",
                self.request.id,
                hooks::status_label(self.status)
            ))
        };
        if self.status != StepStatus::Ready {
            return Err(missing());
        }
        match &self.request.action {
            Action::Live { .. } => return jsonio::read_json(&self.artifact),
            Action::Worker { output_schema, .. } => {
                return worker_step::output(&self.artifact, output_schema.as_deref())?
                    .map(|output| output.value).ok_or_else(missing);
            }
            Action::Native { .. } => return jsonio::read_json(&self.artifact),
            Action::Invoke { .. } => {}
        }
        let result: OperationResult = jsonio::read_json(&self.artifact)?;
        result
            .output
            .filter(|_| result.status == ResultStatus::Ready)
            .map(|output| output.value)
            .ok_or_else(missing)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::agent) enum StepStatus {
    Running,
    Ready,
    NeedsInput,
    NeedsComponent,
    Undetermined,
    Error,
    Interrupted,
    Skipped,
}

impl StepStatus {
    /// worker 回执声明的收尾状态 → 步骤状态。
    ///
    /// 映射表在协议数据文件里（tables.done_status_step_map）：词表与映射都不在
    /// Rust 里抄一份。词表外的词返回 None（调用方按未裁定处理，不许折成 ready）。
    pub(in crate::agent) fn from_worker_status(word: &str) -> Option<StepStatus> {
        let contract = atlas_core::worker_protocol_contract();
        let mapped = contract["tables"]["done_status_step_map"]["value"]
            .get(word)?
            .as_str()?;
        serde_json::from_value(Value::String(mapped.to_owned())).ok()
    }

    /// 「跑完了但没有读数」：未裁定或缺后端。这类状态绝不能折成 ready。
    pub(in crate::agent) fn is_undecided(self) -> bool {
        matches!(self, StepStatus::Undetermined | StepStatus::NeedsComponent)
    }
}

impl From<ResultStatus> for StepStatus {
    fn from(status: ResultStatus) -> Self {
        match status {
            ResultStatus::Ready => Self::Ready,
            ResultStatus::NeedsInput => Self::NeedsInput,
            ResultStatus::NeedsComponent => Self::NeedsComponent,
            ResultStatus::Undetermined => Self::Undetermined,
            ResultStatus::Error => Self::Error,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(in crate::agent) struct Task {
    pub(in crate::agent) schema: String,
    pub id: String,
    pub goal: String,
    pub workspace: PathBuf,
    pub store: PathBuf,
    pub compositions: Option<PathBuf>,
    pub math_methods: Option<PathBuf>,
    pub budget: u64,
    pub used: u64,
    pub paused: bool,
    #[serde(default)]
    pub auto_promote: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookSpec>,
    #[serde(default)]
    pub hook_events_count: u64,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub evolution: Option<evolution::CycleState>,
    pub steps: Vec<Step>,
}

impl Task {
    fn validate_live_step(&self, request: &StepRequest, index: usize) -> Result<(), Fault> {
        if let Action::Native { group, .. } = &request.action {
            return worker_step::native_group(group);
        }
        if let Action::Worker { request, bindings, output_schema, .. } = &request.action {
            worker_step::validate(request, bindings, output_schema.as_deref())?;
            let prior = &self.steps[..index];
            let ids = prior.iter().filter(|s| s.next.as_ref().or_else(||s.attempts.last().map(|a|&a.request))
                .is_some_and(|r| matches!(r.action,Action::Invoke{..} | Action::Worker{..})
                    || live_step::receipt(&r.action).and_then(live_step::Receipt::output).is_some()))
                .map(|s| s.id.clone()).collect();
            let schemas = prior.iter().filter_map(|s| {
                let schema = s.next.as_ref().and_then(|step| worker_step::declared(&step.action))
                    .map(str::to_owned).or_else(|| s.attempts.last()?.result_schema.clone())?;
                Some((s.id.clone(), schema))
            }).collect();
            for (field, binding) in bindings {
                validate::check_live_binding(field, binding, &ids, &schemas)?;
            }
            return Ok(());
        }
        if let Action::Live { request, after, if_eligible } = &request.action {
            let prior = &self.steps[..index];
            live_step::validate(request, after.as_deref(), *if_eligible, |id| {
                prior.iter().find(|step| step.id == id).and_then(live_step::prior_receipt)
            })?;
            if let Some((field,binding)) = live_step::input_binding(request)? {
                let prior_ids: std::collections::BTreeSet<_> = prior.iter().filter(|s| {
                    s.next.as_ref().or_else(|| s.attempts.last().map(|a| &a.request))
                        .is_some_and(|r| matches!(r.action, Action::Invoke { .. } | Action::Worker { .. })
                            || live_step::receipt(&r.action).and_then(live_step::Receipt::output).is_some())
                }).map(|s| s.id.clone()).collect();
                let schemas = prior.iter().filter_map(|s| {
                    let schema = s.attempts.last()?.result_schema.clone()?;
                    Some((s.id.clone(), schema))
                }).collect();
                validate::check_live_binding(field,&binding, &prior_ids, &schemas)?;
            }
        }
        Ok(())
    }

    pub fn enqueue(&mut self, request: StepRequest) -> Result<(), Fault> {
        if self.evolution.is_some(){return Err(Fault::Usage("已声明的进化轮次固定；新研究请建立新的任务".into()));}
        if request.id.trim().is_empty() {
            return Err(Fault::Usage("步骤 id 不能为空".into()));
        }
        if self.steps.iter().any(|step| step.id == request.id) {
            return Err(Fault::Usage(format!(
                "步骤 {} 已存在，重跑用 retry",
                request.id
            )));
        }
        self.validate_live_step(&request, self.steps.len())?;
        self.steps.push(Step {
            id: request.id.clone(),
            next: Some(request),
            attempts: Vec::new(),
        });
        Ok(())
    }

    pub fn retry(&mut self, id: &str, replacement: Option<StepRequest>) -> Result<(), Fault> {
        if self.evolution.is_some(){return Err(Fault::Usage("请从当前实测修订新建进化任务，避免重放已写入的权重".into()));}
        let index = self
            .steps
            .iter()
            .position(|step| step.id == id)
            .ok_or_else(|| Fault::Usage(format!("找不到步骤 {id}")))?;
        let step = &self.steps[index];
        if step.next.is_some() {
            return Err(Fault::Usage(format!("步骤 {id} 已在等待执行")));
        }
        let attempt = step
            .attempts
            .last()
            .ok_or_else(|| Fault::Usage(format!("步骤 {id} 尚无执行记录")))?;
        if matches!(attempt.status, StepStatus::Ready | StepStatus::Running) {
            return Err(Fault::Usage(format!(
                "步骤 {id} 当前状态不可重跑，比较新方案时另建一步"
            )));
        }
        let request = replacement.unwrap_or_else(|| attempt.request.clone());
        if request.id != id {
            return Err(Fault::Usage(format!("替换请求的步骤 id 应为 {id}")));
        }
        self.validate_live_step(&request, index)?;
        self.steps[index].next = Some(request);
        Ok(())
    }

    pub fn ready_output(&self, id: &str) -> Result<Option<TypedValue>, Fault> {
        let Some(attempt) = self
            .steps
            .iter()
            .find(|step| step.id == id)
            .and_then(|step| step.attempts.last())
            .filter(|attempt| attempt.status == StepStatus::Ready)
        else {
            return Ok(None);
        };
        match &attempt.request.action {
            Action::Worker { output_schema, .. } => {
                worker_step::output(&attempt.artifact, output_schema.as_deref())
            }
            Action::Invoke { .. } => {
                let result: OperationResult = jsonio::read_json(&attempt.artifact)?;
                Ok(result.output.filter(|_| result.status == ResultStatus::Ready))
            }
            Action::Live { .. } if live_step::receipt(&attempt.request.action).and_then(live_step::Receipt::output).is_some() => {
                let mut receipt = jsonio::read_json(&attempt.artifact)?;
                live_step::take_output(&attempt.request.action, &mut receipt)
            }
            _ => Ok(None),
        }
    }

    pub fn attempt(&self, id: &str, number: Option<u64>) -> Result<&Attempt, Fault> {
        let step = self
            .steps
            .iter()
            .find(|step| step.id == id)
            .ok_or_else(|| Fault::Usage(format!("找不到步骤 {id}")))?;
        match number {
            Some(number) => step
                .attempts
                .iter()
                .find(|attempt| attempt.number == number),
            None => step.attempts.last(),
        }
        .ok_or_else(|| Fault::Usage(format!("步骤 {id} 没有所请求的执行记录")))
    }

    pub(super) fn running_attempt(&mut self) -> Option<&mut Attempt> {
        self.steps
            .iter_mut()
            .filter_map(|step| step.attempts.last_mut())
            .find(|attempt| attempt.status == StepStatus::Running)
    }

    pub fn interrupt(&mut self) -> bool {
        let mut any = false;
        for step in &mut self.steps {
            let Some(attempt) = step.attempts.last_mut() else {
                continue;
            };
            if attempt.status != StepStatus::Running {
                continue;
            }
            attempt.status = StepStatus::Interrupted;
            attempt.ended_ms = Some(now_ms());
            attempt.has_output = attempt.artifact.is_file();
            any = true;
        }
        if any {
            if let Some(cycle) = &mut self.evolution {
                cycle.stopped = Some("interrupted".into());
            }
        }
        any
    }

    pub fn requeue_interrupted(&mut self) -> usize {
        if self.evolution.is_some() {
            return 0;
        }
        let mut count = 0;
        for step in &mut self.steps {
            if step.next.is_some() {
                continue;
            }
            let Some(attempt) = step.attempts.last() else {
                continue;
            };
            if attempt.status == StepStatus::Interrupted {
                step.next = Some(attempt.request.clone());
                count += 1;
            }
        }
        count
    }

    pub fn status(&self) -> &'static str {
        if let Some(reason)=self.evolution.as_ref().and_then(|cycle|cycle.stopped.as_deref()){
            return if matches!(reason,"rejected"|"round_limit"){"completed"}else{"needs_attention"};
        }
        if self.steps.iter().any(|step| {
            step.attempts
                .last()
                .is_some_and(|attempt| attempt.status == StepStatus::Running)
        }) {
            "running"
        } else if self.paused {
            "paused"
        } else if self.used >= self.budget && self.steps.iter().any(|step| step.next.is_some()) {
            "budget_exhausted"
        } else if self.steps.iter().any(|step| {
            step.next.is_none()
                && step.attempts.last().is_some_and(|attempt| {
                    attempt.status.is_undecided()
                        || (attempt.status != StepStatus::Ready
                            && attempt.status != StepStatus::Skipped
                            && !attempt.request.continue_on_non_ready)
                })
        }) {
            "needs_attention"
        } else if self.steps.iter().any(|step| step.next.is_some()) {
            "ready"
        } else if self.steps.is_empty() {
            "waiting"
        } else {
            "completed"
        }
    }

    /// 跑完但没有读数的步骤（未裁定 / 缺后端）。
    ///
    /// 任务层据此拒绝说「完成」：没测出来就是没测出来。
    pub(in crate::agent) fn undecided_steps(&self) -> Vec<(&str, StepStatus)> {
        self.steps
            .iter()
            .filter_map(|step| {
                let attempt = step.attempts.last()?;
                attempt
                    .status
                    .is_undecided()
                    .then_some((step.id.as_str(), attempt.status))
            })
            .collect()
    }

    /// The worker steps whose receipt predates the closing-status vocabulary:
    /// their Ready was never checked against a status word. The record is
    /// marked, never re-judged.
    pub(in crate::agent) fn legacy_unverified_steps(&self) -> Vec<&str> {
        self.steps
            .iter()
            .filter_map(|step| {
                let attempt = step.attempts.last()?;
                (attempt.status == StepStatus::Ready
                    && attempt.worker_status.is_none()
                    && matches!(&attempt.request.action, Action::Worker { .. }))
                .then_some(step.id.as_str())
            })
            .collect()
    }

    pub fn summary(&self) -> Summary<'_> {
        let legacy = self.legacy_unverified_steps();
        let marked = !legacy.is_empty();
        Summary {
            id: &self.id,
            goal: &self.goal,
            status: self.status(),
            paused: self.paused,
            used: self.used,
            budget: self.budget,
            steps: self.steps.len(),
            legacy_unverified: marked,
            legacy_unverified_steps: legacy,
            legacy_unverified_note: legacy_note(marked),
        }
    }

    pub fn view(&self) -> TaskView<'_> {
        let legacy = self.legacy_unverified_steps();
        let marked = !legacy.is_empty();
        TaskView {
            status: self.status(),
            task: self,
            legacy_unverified: marked,
            legacy_unverified_steps: legacy,
            legacy_unverified_note: legacy_note(marked),
        }
    }
}

/// The wording a legacy record carries: it was written before the closing
/// status vocabulary existed, so Ready was never verified.
const LEGACY_UNVERIFIED_NOTE: &str =
    "该记录写入时还没有收尾状态词表：worker 回执没有 done.status，Ready 未经验证（不改判，只标记）";

fn legacy_note(present: bool) -> Option<&'static str> {
    present.then_some(LEGACY_UNVERIFIED_NOTE)
}

#[derive(Serialize)]
pub(in crate::agent) struct Summary<'a> {
    pub id: &'a str,
    pub goal: &'a str,
    pub status: &'static str,
    pub paused: bool,
    pub used: u64,
    pub budget: u64,
    pub steps: usize,
    /// The record was written before the closing-status vocabulary existed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub legacy_unverified: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub legacy_unverified_steps: Vec<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legacy_unverified_note: Option<&'static str>,
}

#[derive(Serialize)]
pub(in crate::agent) struct TaskView<'a> {
    status: &'static str,
    #[serde(flatten)]
    task: &'a Task,
    /// The record was written before the closing-status vocabulary existed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    legacy_unverified: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    legacy_unverified_steps: Vec<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    legacy_unverified_note: Option<&'static str>,
}
