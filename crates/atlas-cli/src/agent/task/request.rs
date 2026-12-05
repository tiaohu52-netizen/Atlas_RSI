//! 请求的形状：条件、循环、任务请求、步骤请求与动作。

use super::*;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(in crate::agent) enum StepCondition {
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
pub(in crate::agent) struct LoopSpec {
    pub max_iterations: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<StepCondition>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub(in crate::agent) struct TaskRequest {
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
pub(in crate::agent) struct StepRequest {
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
pub(in crate::agent) enum Action {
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
