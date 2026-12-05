//! 工具目录：工具身份、发布的 schema 与背后的合约。

use schemars::schema_for;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::actions::TASK_ACTIONS;

use super::*;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Tool {
    AtlasEnvironment,
    AtlasCatalog,
    AtlasSchema,
    AtlasInvoke,
    AtlasTask,
    AtlasCheck,
    AtlasLive,
    AtlasWatch,
    AtlasGuide,
    AtlasDoctor,
    AtlasFocus,
    AtlasNarrate,
    AtlasResearch,
    AtlasPipeline,
    AtlasEvolve,
}

impl Tool {
    /// 工具名：与 `definitions()` 发布的 `name` 同源（同一份 serde 重命名），
    /// 参数被拒时用它点名工具。
    pub(super) fn label(self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|value| value.as_str().map(str::to_string))
            .unwrap_or_else(|| "atlas_tool".to_string())
    }
}

/// The agent-side contracts behind the envelopes. They are not registry
/// artifacts, but the caller must still be able to read the full contract.
const AGENT_SCHEMAS: &[&str] = &[
    "atlas.agent_task_request/1",
    "atlas.agent_step_request/1",
    "atlas.agent_research_request/1",
    "atlas.agent_live_call/1",
];

pub(in crate::agent) fn definitions() -> Vec<Value> {
    vec![
        definition::<EnvironmentArgs>(
            Tool::AtlasEnvironment,
            "Read the native runtime, Worker/Python resolution, route-table workflow_guide (routes + soundness rules), MCP/CLI/desktop entry points, and full declarative task-programming JSON Schemas.",
        ),
        definition::<CatalogArgs>(
            Tool::AtlasCatalog,
            "Discover typed operations across Atlas components (including component='worker' and worker.* ops), model.* versioning/evolution, formulas, and Worker ops. Filter by component, output schema or operation name; set coverage=true to inspect full Agent, planner, Worker, formula, backend and CLI coverage + summary counts.",
        ),
        definition::<SchemaArgs>(
            Tool::AtlasSchema,
            "List all registered artifact types or retrieve the full JSON Schema for any contract (including atlas.agent_task_request/1, atlas.agent_step_request/1, atlas.agent_research_request/1 and atlas.agent_live_call/1).",
        ),
        definition::<InvokeArgs>(
            Tool::AtlasInvoke,
            "Execute any typed catalog operation directly and receive the typed Atlas result.",
        ),
        envelope_definition(
            Tool::AtlasTask,
            "Drive autonomous research (research), multi-round cooperative weight evolution (evolve), and persistent declarative task pipelines (validate, create, queue, run, pause, resume, retry, show, list, result) spanning invoke, worker, live and native steps. Superseded for new callers by atlas_research / atlas_pipeline / atlas_evolve; every one of the 12 actions stays available here for backward compatibility.",
            TASK_ACTIONS,
        ),
        definition::<CheckArgs>(
            Tool::AtlasCheck,
            "Check and arithmetically replay JSON artifacts and edit/validation receipts with the same rules as atlas check.",
        ),
        envelope_definition(
            Tool::AtlasLive,
            "Control a resident model session at an acknowledged token boundary: open, list parameters, generate step-by-step (optionally scoring reference tokens and hash_logits), observe module activations, edit weights with revision checks, swap loop handoff programs, measure cooperative edit candidates, adopt eligible proposals, or restore/close.",
            LIVE_ACTIONS,
        ),
        definition::<WatchArgs>(
            Tool::AtlasWatch,
            "Read-only drain of a task's state changes and hook events since a cursor. Returns events plus next_cursor; pass next_cursor back to continue without duplicates. Never mutates the task.",
        ),
        definition::<GuideArgs>(
            Tool::AtlasGuide,
            "Read the Agent route table (workflow_guide) plus the reliability rules an external agent must not fold: call atlas_doctor first (the CLI runs the same catalog/registry/port self-check as atlas doctor) and never treat mean token NLL as a verdict (uncalibrated means undetermined), and report missing / needs_backend / undetermined as-is.",
        ),
        definition::<DoctorArgs>(
            Tool::AtlasDoctor,
            "Self-check assembled from the existing Atlas surfaces: worker interpreter resolution, registered backends, worker operation count and status, the same catalog/registry/port/planner checks as 'atlas capability doctor', and the known gaps. Reports missing / needs_backend as labels, never as false or zero.",
        ),
        definition::<FocusArgs>(
            Tool::AtlasFocus,
            "Set or read the current research object (same contract as 'atlas agent focus'): model, frame and device. With no arguments it returns the current research context.",
        ),
        definition::<NarrateArgs>(
            Tool::AtlasNarrate,
            "Submit a narration card to the resident workspace host (same contract as 'atlas agent narrate <card.json> --evidence <receipt>'). The host hashes the evidence bytes and only then marks the card verified; a card without matching evidence stays unverified.",
        ),
        envelope_definition(
            Tool::AtlasResearch,
            "Run one autonomous study: action=research with a goal request, a model request (model/trials/device) or a preset. Program-shaped requests (steps/solve) belong to atlas_pipeline.",
            RESEARCH_ACTIONS,
        ),
        envelope_definition(
            Tool::AtlasPipeline,
            "Declarative multi-step task pipeline: validate, create, queue, run, pause, resume, retry, show, list, result. Same behaviour as the matching atlas_task actions, in a smaller schema.",
            PIPELINE_ACTIONS,
        ),
        envelope_definition(
            Tool::AtlasEvolve,
            "Multi-round cooperative weight evolution on a resident session (same behaviour as atlas_task action=evolve), in a smaller schema.",
            EVOLVE_ACTIONS,
        ),
    ]
}

fn definition<T: JsonSchema>(tool: Tool, description: &str) -> Value {
    let mut schema = serde_json::to_value(schema_for!(T)).expect("JSON Schema is serializable");
    schema["type"] = json!("object");
    json!({"name": tool, "description": description, "inputSchema": schema})
}

/// Publish an envelope: the action names, the required fields of each action and
/// nothing else. The compiled contract stays behind `atlas_schema`.
fn envelope_definition(tool: Tool, description: &str, actions: &[envelope::Action]) -> Value {
    json!({
        "name": tool,
        "description": description,
        "inputSchema": envelope::schema(actions),
    })
}

pub(super) fn schema(requested: Option<&str>) -> Result<Value, Fault> {
    if let Some(requested) = requested {
        if let Some(found) = agent_schema(requested) {
            return Ok(found);
        }
        let kind = atlas_registry::kind_of_schema(requested).unwrap_or(requested);
        let definition = atlas_registry::schema_of(kind)
            .ok_or_else(|| Fault::Usage(format!("找不到类型 {requested}")))?;
        Ok(json!({"kind": kind, "definition": definition}))
    } else {
        let mut schemas: Vec<Value> = atlas_registry::entries().iter().map(|entry| {
            json!({"kind": entry.kind, "schema": entry.schema_id, "family": entry.family})
        }).collect();
        schemas.extend(
            AGENT_SCHEMAS
                .iter()
                .map(|id| json!({"kind": id, "schema": id, "family": "agent"})),
        );
        Ok(json!({"schemas": schemas}))
    }
}

/// The full contract behind an envelope. The envelopes stay thin; the contract
/// is still readable, one call away.
fn agent_schema(requested: &str) -> Option<Value> {
    let definition = match requested {
        "atlas.agent_task_request/1" => schema_for!(TaskRequest),
        "atlas.agent_step_request/1" => schema_for!(StepRequest),
        "atlas.agent_research_request/1" => schema_for!(ResearchRequest),
        "atlas.agent_live_call/1" => schema_for!(LiveCall),
        _ => return None,
    };
    Some(json!({"kind": requested, "definition": definition}))
}
