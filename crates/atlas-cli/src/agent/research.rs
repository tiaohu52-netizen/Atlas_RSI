//! Start a goal-driven investigation with the native planner and task runner.

use super::run;
use super::task::{Action, StepRequest, Task, TaskRequest, Tasks, REQUEST_SCHEMA};
use crate::Fault;
use atlas_core::cooperative_edit::{EditBudget, EditCase, EditPolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
mod campaign;
mod efficiency;
mod execution;
mod handoff;
mod explore;
pub(super) mod derive;

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
pub(super) enum ResearchRequest {
    /// Request named products from available observations and typed operations.
    Derived(derive::Request),
    /// Explore an unfamiliar model using its available observations.
    Explore(explore::Request),
    /// Shorthand for previously published study programs.
    Preset(Preset),
    /// Caller-defined steps, catalog route search, or both in one program.
    Program(#[serde(deserialize_with = "read_program")] TaskRequest),
}

fn read_program<'de, D: serde::Deserializer<'de>>(input: D) -> Result<TaskRequest, D::Error> {
    let doc = Value::deserialize(input)?;
    if doc.get("derive").is_some() {
        return Err(serde::de::Error::custom("derive must use the dedicated research request without additional steps or solve"));
    }
    // Task envelopes accept extensions. A mistyped preset must not silently start an empty task.
    if doc.get("steps").is_none() && doc.get("solve").is_none() && doc["schema"] != REQUEST_SCHEMA {
        return Err(serde::de::Error::custom("研究请求需要 steps、solve 或任务类型"));
    }
    serde_json::from_value(doc).map_err(serde::de::Error::custom)
}

#[derive(Deserialize, JsonSchema)]
#[serde(untagged)]
pub(super) enum Preset {
    Model(ModelResearch),
    Rsi(campaign::Campaign),
    Internal(InternalResearch),
    Efficiency(efficiency::Research),
    Handoff(handoff::Research),
    Execution(execution::Research),
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct InternalResearch {
    id: String,
    goal: String,
    budget: u64,
    internal: atlas_recursion::rsi::hidden_edit::Study,
}

/// Evidence and resource limits only. The resident investigator chooses its targets and trials.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelResearch {
    id: String,
    goal: String,
    budget: u64,
    investigate: Investigation,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Investigation {
    model: String,
    device: String,
    cases: Vec<EditCase>,
    /// Desired mean continuation negative log likelihood in each supervised goal group.
    target_nll: BTreeMap<String, f64>,
    policy: EditPolicy,
    limits: EditBudget,
    /// Maximum Frobenius norm of an update relative to the selected weight rectangle.
    relative_radius: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<DecodeTiming>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct DecodeTiming {
    target_seconds: f64,
    min_speedup: f64,
    max_logit_error: f64,
    pairs: usize,
    decode_tokens: usize,
}

pub(super) fn start(tasks: &Tasks, req: ResearchRequest) -> Result<Task, Fault> {
    let program = match req {
        ResearchRequest::Derived(request) => derive::program(request,&tasks.root)?,
        ResearchRequest::Explore(request) => request.program(tasks)?,
        ResearchRequest::Program(program) => program,
        ResearchRequest::Preset(preset) => expand(preset)?,
    };
    let task = tasks.create(program)?;
    if task.budget == 0 {
        return Ok(task);
    }
    run::background(tasks, &task.id, None, false, false, 1)
}

pub(super) fn from_model(args: &crate::Args, model: &str) -> Result<ResearchRequest, Fault> {
    Ok(ResearchRequest::Explore(explore::Request::from_args(args, model)?))
}

fn expand(preset: Preset) -> Result<TaskRequest, Fault> {
    let (id, goal, budget, steps) = match preset {
        Preset::Handoff(r) => {
            let steps = r.steps()?;
            (r.id, r.goal, r.budget, steps)
        }
        Preset::Execution(r) => {
            let steps = r.steps()?;
            (r.id, r.goal, r.budget, steps)
        }
        Preset::Efficiency(r) => {
            let steps = r.steps()?;
            (r.id, r.goal, r.budget, steps)
        }
        Preset::Internal(r) => {
            let options = BTreeMap::from([("device".into(), r.internal.device.clone())]);
            let request = json!({"op":"loop_weight_edit","id":r.id,"study":r.internal});
            let mut edit = StepRequest::new(
                "edit",
                Action::Worker {
                    request,
                    options,
                    bindings: BTreeMap::new(),
                    output_schema: Some(atlas_recursion::rsi::hidden_edit::REPORT.into()),
                },
            );
            edit.actor = Some("Atlas".into());
            edit.reason = Some(
                "Fit a physical weight update to the unedited model's final loop state".into(),
            );
            (r.id, r.goal, r.budget, vec![edit])
        }
        Preset::Rsi(r) => {
            let steps = r.steps()?;
            (r.id, r.goal, r.budget, steps)
        }
        Preset::Model(r) => {
            let mut options = BTreeMap::new();
            options.insert("device".into(), r.investigate.device.clone());
            let request =
                json!({"op":"model_research", "id":r.id, "goal":r.goal, "study":r.investigate});
            let mut step = StepRequest::new(
                "investigate",
                Action::Worker {
                    request,
                    options,
                    bindings: BTreeMap::new(),
                    output_schema: None,
                },
            );
            step.actor = Some("Atlas".into());
            step.reason = Some("Select trials from measurements of the resident model".into());
            (r.id, r.goal, r.budget, vec![step])
        }
    };
    Ok(TaskRequest {
        schema: REQUEST_SCHEMA.into(),
        id,
        goal,
        budget,
        steps,
        workspace: None,
        store: None,
        solve: None,
        auto_promote: true,
        hooks: Vec::new(),
    })
}
