//! Task records outlive the caller and the process that runs a step.

pub(super) mod live_step;
pub(crate) mod worker_step;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use atlas_assembly::{AssemblyIssue, InputValue, Invocation, OperationResult, ResultStatus, TypedValue};
use atlas_capability::cooperation::{CooperationRequest, SCHEMA_COOPERATION_REQUEST};
use fs2::FileExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::hooks::HookSpec;
use crate::{jsonio, Fault};

pub(super) const REQUEST_SCHEMA: &str = "atlas.agent_task_request/1";
const TASK_SCHEMA: &str = "atlas.agent_task/1";

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum StepCondition {
    Always,
    StepStatus {
        step: String,
        status: String,
    },
    PointerEquals {
        step: String,
        #[serde(default)]
        pointer: String,
        equals: Value,
    },
    All {
        conditions: Vec<StepCondition>,
    },
    Any {
        conditions: Vec<StepCondition>,
    },
    Not {
        condition: Box<StepCondition>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub(super) struct LoopSpec {
    pub max_iterations: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<StepCondition>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub(super) struct TaskRequest {
    /// Request type is atlas.agent_task_request/1.
    #[serde(default = "task_request_schema")]
    pub schema: String,
    pub id: String,
    pub goal: String,
    /// Number of step attempts the task can start.
    pub budget: u64,
    pub workspace: Option<PathBuf>,
    pub store: Option<PathBuf>,
    /// Select and evaluate routes from supplied values to the requested result types.
    pub solve: Option<CooperationRequest>,
    /// Promote newly discovered formulas and crystallized compositions inside the live session.
    #[serde(default)]
    pub auto_promote: bool,
    /// Task-level lifecycle hooks (`pre_task`, `post_task`, `pre_step`, `post_step`, `on_status`, `on_failure`, ...).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookSpec>,
    #[serde(default)]
    pub steps: Vec<StepRequest>,
}

fn task_request_schema() -> String {
    REQUEST_SCHEMA.into()
}

#[derive(Clone, Serialize, Deserialize, JsonSchema)]
pub(super) struct StepRequest {
    pub id: String,
    pub actor: Option<String>,
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<StepCondition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_spec: Option<LoopSpec>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub continue_on_non_ready: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookSpec>,
    #[serde(flatten)]
    pub action: Action,
}

impl StepRequest {
    pub fn new(id: impl Into<String>, action: Action) -> Self {
        Self {
            id: id.into(),
            actor: None,
            reason: None,
            depends_on: Vec::new(),
            when: None,
            loop_spec: None,
            continue_on_non_ready: false,
            hooks: Vec::new(),
            action,
        }
    }
}

#[derive(Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Action {
    Invoke {
        invocation: Invocation,
        variant: Option<String>,
    },
    Worker {
        request: Value,
        #[serde(default)]
        options: BTreeMap<String, String>,
        /// Typed values supplied to vacant top-level Worker input fields.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        bindings: BTreeMap<String, InputValue>,
        /// Require a matching typed value in the successful done.output receipt.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_schema: Option<String>,
    },
    /// Explicit one-shot invocation of this Atlas executable in the task workspace.
    Native { group: String, args: Vec<String> },
    /// Call the resident model host shared with this task root.
    Live {
        #[schemars(with = "live_step::DeferredCall")]
        request: Value,
        /// Inherit the session and required token boundary from an earlier successful live step.
        #[serde(skip_serializing_if = "Option::is_none")]
        after: Option<String>,
        /// For an adopt step bound to a trial, record a verified no-write boundary if rejected.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        if_eligible: bool,
    },
}

impl Action {
    pub fn label(&self) -> Cow<'_, str> {
        match self {
            Self::Native { group, .. } => Cow::Owned(format!("atlas.{group}")),
            Self::Invoke { invocation, .. } => Cow::Borrowed(&invocation.operation),
            Self::Worker { request, .. } => request
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or("worker")
                .into(),
            Self::Live { request, .. } => request
                .get("action")
                .and_then(Value::as_str)
                .map_or(Cow::Borrowed("live"), |action| {
                    Cow::Owned(format!("live.{action}"))
                }),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Step {
    pub id: String,
    pub next: Option<StepRequest>,
    pub attempts: Vec<Attempt>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Attempt {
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
    pub issues: Vec<AssemblyIssue>,
    pub error: Option<String>,
}

impl Attempt {
    pub fn value(&self) -> Result<Value, Fault> {
        let missing =
            || Fault::Runtime(format!("步骤 {} 的这次执行没有可导出的值", self.request.id));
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
pub(super) enum StepStatus {
    Running,
    Ready,
    NeedsInput,
    NeedsComponent,
    Undetermined,
    Error,
    Interrupted,
    Skipped,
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
pub(super) struct Task {
    pub(super) schema: String,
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
    pub evolution: Option<super::evolution::CycleState>,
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
                super::validate::check_live_binding(field, binding, &ids, &schemas)?;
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
                super::validate::check_live_binding(field,&binding, &prior_ids, &schemas)?;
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

    fn running_attempt(&mut self) -> Option<&mut Attempt> {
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
                    attempt.status != StepStatus::Ready
                        && attempt.status != StepStatus::Skipped
                        && !attempt.request.continue_on_non_ready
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

    pub fn summary(&self) -> Summary<'_> {
        Summary {
            id: &self.id,
            goal: &self.goal,
            status: self.status(),
            paused: self.paused,
            used: self.used,
            budget: self.budget,
            steps: self.steps.len(),
        }
    }

    pub fn view(&self) -> TaskView<'_> {
        TaskView {
            status: self.status(),
            task: self,
        }
    }
}

#[derive(Serialize)]
pub(super) struct Summary<'a> {
    pub id: &'a str,
    pub goal: &'a str,
    pub status: &'static str,
    pub paused: bool,
    pub used: u64,
    pub budget: u64,
    pub steps: usize,
}

#[derive(Serialize)]
pub(super) struct TaskView<'a> {
    status: &'static str,
    #[serde(flatten)]
    task: &'a Task,
}

pub(super) struct Tasks {
    pub root: PathBuf,
}

impl Tasks {
    pub fn default_store(&self, workspace: &Path) -> PathBuf {
        env_path("ATLAS_STORE", workspace).unwrap_or_else(|| self.root.join("store"))
    }

    pub fn dir(&self, id: &str) -> PathBuf {
        self.root
            .join("tasks")
            .join(hex::encode(Sha256::digest(id.as_bytes())))
    }

    pub fn create(&self, request: TaskRequest) -> Result<Task, Fault> {
        self.create_with_cycle(request, None)
    }

    pub fn create_with_cycle(&self, request: TaskRequest, cycle:Option<super::evolution::CycleState>) -> Result<Task, Fault> {
        if request.schema != REQUEST_SCHEMA
            || request.id.trim().is_empty()
            || request.goal.trim().is_empty()
        {
            return Err(Fault::Usage(format!(
                "提交 {REQUEST_SCHEMA}，并填写 id 和 goal"
            )));
        }
        super::validate::ensure_valid(&request)?;
        let cwd = std::env::current_dir().map_err(runtime)?;
        let workspace = request
            .workspace
            .map_or_else(|| super::workspace_path(&cwd), |path| cwd.join(path));
        let store = request.store.map_or_else(
            || self.default_store(&workspace),
            |path| workspace.join(path),
        );
        let mut task = Task {
            schema: TASK_SCHEMA.into(),
            id: request.id,
            goal: request.goal,
            store,
            compositions: env_path(crate::catalog::COMPOSITIONS_ENV, &workspace),
            math_methods: env_path("ATLAS_MATH_METHODS", &workspace),
            workspace,
            budget: request.budget,
            used: 0,
            paused: false,
            auto_promote: request.auto_promote,
            hooks: request.hooks,
            hook_events_count: 0,
            evolution: None,
            steps: Vec::new(),
        };
        if let Some(request) = request.solve {
            let operation = "capability.cooperate";
            let mut solve_step = StepRequest::new(
                operation,
                Action::Invoke {
                    invocation: Invocation {
                        operation: operation.into(),
                        inputs: BTreeMap::from([(
                            "request".into(),
                            InputValue::Inline {
                                value: atlas_assembly::TypedValue {
                                    schema: SCHEMA_COOPERATION_REQUEST.into(),
                                    value: serde_json::to_value(request).map_err(runtime)?,
                                },
                            },
                        )]),
                        id: None,
                    },
                    variant: None,
                },
            );
            solve_step.actor = Some("atlas".into());
            solve_step.reason = Some(task.goal.clone());
            task.enqueue(solve_step)?;
        }
        for step in request.steps {
            task.enqueue(step)?;
        }
        task.evolution = cycle;
        let dir = self.dir(&task.id);
        fs::create_dir_all(&dir).map_err(runtime)?;
        let _guard = lock_state(&dir)?;
        let path = dir.join("task.json");
        if path.try_exists().map_err(runtime)? {
            return Err(Fault::Usage(format!("任务 {} 已存在", task.id)));
        }
        jsonio::write_json(path, &task)?;
        Ok(task)
    }

    pub fn show(&self, id: &str) -> Result<Task, Fault> {
        self.read_dir(&self.dir(id))
    }

    pub fn queue(&self, id: &str, request: StepRequest) -> Result<Task, Fault> {
        edit(&self.dir(id), |task| task.enqueue(request)).map(|(task, ())| task)
    }

    pub fn retry(&self, id: &str, step: &str, request: Option<StepRequest>) -> Result<Task, Fault> {
        self.show(id)?;
        edit(&self.dir(id), |task| task.retry(step, request)).map(|(task, ())| task)
    }

    pub fn pause(&self, id: &str, paused: bool) -> Result<Task, Fault> {
        edit(&self.dir(id), |task| {
            task.paused = paused;
            Ok(())
        })
        .map(|(task, ())| task)
    }

    pub fn list(&self) -> Result<Vec<Task>, Fault> {
        let base = self.root.join("tasks");
        let dirs = match fs::read_dir(base) {
            Ok(dirs) => dirs,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(runtime(error)),
        };
        let mut tasks = Vec::new();
        for entry in dirs {
            let dir = entry.map_err(runtime)?.path();
            if dir.join("task.json").try_exists().map_err(runtime)? {
                tasks.push(self.read_dir(&dir)?);
            }
        }
        tasks.sort_by(|left, right| left.id.cmp(&right.id));
        Ok(tasks)
    }

    fn read_dir(&self, dir: &Path) -> Result<Task, Fault> {
        let mut task: Task = jsonio::read_json(dir.join("task.json"))?;
        if task.running_attempt().is_some() {
            // A lock is held for the lifetime of the runner. An interrupted process
            // releases it even when the last durable record still says running.
            if let Some(_runner) = try_runner(dir)? {
                task = edit(dir, |task| {
                    task.interrupt();
                    Ok(())
                })?
                .0;
            }
        }
        Ok(task)
    }
}

pub(super) fn edit<T>(
    dir: &Path,
    change: impl FnOnce(&mut Task) -> Result<T, Fault>,
) -> Result<(Task, T), Fault> {
    let _guard = lock_state(dir)?;
    let path = dir.join("task.json");
    let mut task = jsonio::read_json(&path)?;
    let result = change(&mut task)?;
    jsonio::write_json(path, &task)?;
    Ok((task, result))
}

fn open_lock(path: &Path) -> Result<File, Fault> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|error| Fault::Runtime(format!("打开 {}：{error}", path.display())))
}

fn lock_state(dir: &Path) -> Result<File, Fault> {
    let file = open_lock(&dir.join("state.lock"))?;
    FileExt::lock_exclusive(&file).map_err(runtime)?;
    Ok(file)
}

pub(super) fn try_runner(dir: &Path) -> Result<Option<File>, Fault> {
    let file = open_lock(&dir.join("runner.lock"))?;
    match FileExt::try_lock_exclusive(&file) {
        Ok(()) => Ok(Some(file)),
        Err(error) if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() => {
            Ok(None)
        }
        Err(error) => Err(runtime(error)),
    }
}

fn env_path(name: &str, base: &Path) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(|value| base.join(value))
}

pub(super) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) fn runtime(error: impl std::fmt::Display) -> Fault {
    Fault::Runtime(error.to_string())
}
