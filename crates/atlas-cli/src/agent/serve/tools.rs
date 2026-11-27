//! Tools share the CLI's catalog, task store, and verifier.

mod coverage;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use atlas_assembly::Invocation;
use schemars::{schema_for, JsonSchema};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};

use super::super::{
    environment,
    live::{LiveCall, LiveRuntime},
    local_host,
    research::{self, ResearchRequest},
    run,
    task::{runtime, Action, StepRequest, Task, TaskRequest, Tasks},
    validate,
};
use crate::{component::Invoker, jsonio, Fault};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Tool {
    AtlasEnvironment,
    AtlasCatalog,
    AtlasSchema,
    AtlasInvoke,
    AtlasTask,
    AtlasCheck,
    AtlasLive,
    AtlasWatch,
}

#[derive(Deserialize)]
pub(in crate::agent) struct ToolCall {
    name: Tool,
    #[serde(default = "empty_object")]
    arguments: Value,
}

fn empty_object() -> Value {
    json!({})
}

#[derive(Deserialize, JsonSchema)]
struct EnvironmentArgs {}

#[derive(Deserialize, JsonSchema)]
struct CatalogArgs {
    /// Look up a single operation and its variants.
    operation: Option<String>,
    /// List operations with this output schema.
    output_schema: Option<String>,
    /// List operations belonging to this component, for example model.
    component: Option<String>,
    /// Inventory every declared operation, the planner's eligible subset, formulas,
    /// Worker operations, backend manifests and native CLI command groups.
    #[serde(default)]
    coverage: bool,
}

#[derive(Deserialize, JsonSchema)]
struct SchemaArgs {
    /// Schema ID (for example atlas.specimen_lab_request/1) or registry kind.
    schema: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct InvokeArgs {
    invocation: Invocation,
    variant: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct CheckArgs {
    artifact: Value,
    kind: Option<String>,
    /// Model edit receipts reference this store. Defaults to the server's task store.
    store: Option<PathBuf>,
}

#[derive(Deserialize, JsonSchema)]
struct WatchArgs {
    id: String,
    /// Cursor returned by a previous watch call; omit to start from the beginning.
    #[serde(default)]
    cursor: Option<Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
enum TaskCall {
    Research(ResearchRequest),
    Evolve(super::super::evolution::CycleRequest),
    Validate {
        request: TaskRequest,
    },
    Create {
        request: TaskRequest,
    },
    Queue {
        id: String,
        step: StepRequest,
    },
    Run {
        id: String,
        step: Option<String>,
        #[serde(default)]
        next: bool,
        #[serde(default)]
        resume: bool,
        #[serde(default)]
        parallel: Option<usize>,
    },
    Pause {
        id: String,
    },
    Resume {
        id: String,
    },
    Retry {
        id: String,
        step: String,
        request: Option<StepRequest>,
    },
    Show {
        id: String,
    },
    List,
    Result {
        id: String,
        step: String,
        attempt: Option<u64>,
        #[serde(default)]
        part: ResultPart,
    },
}

#[derive(Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ResultPart {
    #[default]
    Artifact,
    Value,
    Stderr,
}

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
            "List all registered artifact types or retrieve the full JSON Schema for any contract.",
        ),
        definition::<InvokeArgs>(
            Tool::AtlasInvoke,
            "Execute any typed catalog operation directly and receive the typed Atlas result.",
        ),
        definition::<TaskCall>(
            Tool::AtlasTask,
            "Drive autonomous research (research), multi-round cooperative weight evolution (evolve), and persistent declarative task pipelines (validate, create, queue, run, pause, resume, retry, show, list, result) spanning invoke, worker, live and native steps.",
        ),
        definition::<CheckArgs>(
            Tool::AtlasCheck,
            "Check and arithmetically replay JSON artifacts and edit/validation receipts with the same rules as atlas check.",
        ),
        definition::<LiveCall>(
            Tool::AtlasLive,
            "Control a resident model session at an acknowledged token boundary: open, list parameters, generate step-by-step (optionally scoring reference tokens and hash_logits), observe module activations, edit weights with revision checks, swap loop handoff programs, measure cooperative edit candidates, adopt eligible proposals, or restore/close.",
        ),
        definition::<WatchArgs>(
            Tool::AtlasWatch,
            "Read-only drain of a task's state changes and hook events since a cursor. Returns events plus next_cursor; pass next_cursor back to continue without duplicates. Never mutates the task.",
        ),
    ]
}

fn definition<T: JsonSchema>(tool: Tool, description: &str) -> Value {
    let mut schema = serde_json::to_value(schema_for!(T)).expect("JSON Schema is serializable");
    schema["type"] = json!("object");
    json!({"name": tool, "description": description, "inputSchema": schema})
}

pub(in crate::agent) struct Service<'a> {
    tasks: &'a Tasks,
    workspace: &'a Path,
    store: PathBuf,
    invoker: Option<Invoker>,
}

impl<'a> Service<'a> {
    pub(in crate::agent) fn new(tasks: &'a Tasks, workspace: &'a Path) -> Self {
        Self {
            tasks,
            workspace,
            store: tasks.default_store(workspace),
            invoker: None,
        }
    }

    pub(super) fn call(&mut self, call: ToolCall) -> Result<Value, Fault> {
        self.call_at(call, None)
    }

    pub(in crate::agent) fn call_at(
        &mut self,
        call: ToolCall,
        live: Option<&LiveRuntime>,
    ) -> Result<Value, Fault> {
        let arguments = call.arguments;
        match call.name {
            Tool::AtlasEnvironment => {
                arguments_as::<EnvironmentArgs>(arguments)?;
                Ok(environment::manifest(&self.tasks.root, self.workspace))
            }
            Tool::AtlasCatalog => {
                let args: CatalogArgs = arguments_as(arguments)?;
                if args.coverage {
                    if args.operation.is_some()
                        || args.component.is_some()
                        || args.output_schema.is_some()
                    {
                        return Err(Fault::Usage("完整能力清单不接受单项过滤".into()));
                    }
                    return coverage::inventory(self.invoker()?.catalog());
                }
                self.catalog(
                    args.operation.as_deref(),
                    args.component.as_deref(),
                    args.output_schema.as_deref(),
                )
            }
            Tool::AtlasSchema => {
                let args: SchemaArgs = arguments_as(arguments)?;
                schema(args.schema.as_deref())
            }
            Tool::AtlasInvoke => {
                let args: InvokeArgs = arguments_as(arguments)?;
                let result = self.invoker()?.call(
                    &args.invocation,
                    args.variant.as_deref(),
                    &BTreeMap::new(),
                );
                serde_json::to_value(result).map_err(runtime)
            }
            Tool::AtlasTask => task(self.tasks, arguments_as(arguments)?),
            Tool::AtlasLive => {
                let request = arguments_as(arguments)?;
                match live {
                    Some(host) => host.call(request),
                    None => local_host::call(&self.tasks.root, &request),
                }
            }
            Tool::AtlasCheck => {
                let args: CheckArgs = arguments_as(arguments)?;
                let (_, report) = crate::commands::check_document(
                    &args.artifact,
                    args.kind.as_deref(),
                    Some(args.store.as_deref().unwrap_or(&self.store)),
                )?;
                serde_json::to_value(report).map_err(runtime)
            }
            Tool::AtlasWatch => {
                let args: WatchArgs = arguments_as(arguments)?;
                super::super::watch::snapshot(self.tasks, &args.id, args.cursor)
            }
        }
    }

    pub(in crate::agent) fn catalog(
        &mut self,
        operation: Option<&str>,
        component: Option<&str>,
        output: Option<&str>,
    ) -> Result<Value, Fault> {
        let use_worker = operation.is_some_and(|id| id.starts_with("worker."))
            || component == Some("worker");
        if let Some(id) = operation {
            let catalog = if use_worker {
                self.invoker()?.worker_catalog()
            } else {
                self.invoker()?.catalog()
            };
            let entry = catalog
                .operation(id)
                .ok_or_else(|| Fault::Usage(format!("找不到操作 {id}")))?;
            Ok(json!({"operation":entry,"variants":catalog.variants(id)}))
        } else if component.is_some() || output.is_some() {
            if use_worker || (component.is_none() && output.is_some()) {
                let matches = self
                    .invoker()?
                    .worker_catalog()
                    .matching_operations(component, output);
                return Ok(json!({"operations": matches}));
            }
            let native_matches = self.invoker()?.catalog().matching_operations(component, output);
            Ok(json!({"operations": native_matches}))
        } else {
            Ok(self.invoker()?.catalog().manifest())
        }
    }

    fn invoker(&mut self) -> Result<&Invoker, Fault> {
        if self.invoker.is_none() {
            self.invoker = Some(Invoker::open(Some(&self.store), None)?);
        }
        Ok(self.invoker.as_ref().expect("invoker opened"))
    }
}

pub(in crate::agent) fn coverage(tasks: &Tasks, workspace: &Path) -> Result<Value, Fault> {
    let mut service = Service::new(tasks, workspace);
    coverage::inventory(service.invoker()?.catalog())
}

fn arguments_as<T: DeserializeOwned>(arguments: Value) -> Result<T, Fault> {
    serde_json::from_value(arguments)
        .map_err(|error| Fault::Usage(format!("工具参数有误：{error}")))
}

fn schema(requested: Option<&str>) -> Result<Value, Fault> {
    if let Some(requested) = requested {
        let kind = atlas_registry::kind_of_schema(requested).unwrap_or(requested);
        let definition = atlas_registry::schema_of(kind)
            .ok_or_else(|| Fault::Usage(format!("找不到类型 {requested}")))?;
        Ok(json!({"kind": kind, "definition": definition}))
    } else {
        let schemas: Vec<_> = atlas_registry::entries().iter().map(|entry| {
            json!({"kind": entry.kind, "schema": entry.schema_id, "family": entry.family})
        }).collect();
        Ok(json!({"schemas": schemas}))
    }
}

fn task(tasks: &Tasks, request: TaskCall) -> Result<Value, Fault> {
    let task = match request {
        TaskCall::Research(request) => research::start(tasks, request)?,
        TaskCall::Evolve(request) => super::super::evolution::start(tasks, request)?,
        TaskCall::Validate { request } => return validate::report(&request),
        TaskCall::Create { request } => tasks.create(request)?,
        TaskCall::Queue { id, step } => tasks.queue(&id, step)?,
        TaskCall::Run { id, step, next, resume, parallel } => {
            run::background(tasks, &id, step.as_deref(), next, resume, parallel.unwrap_or(1).max(1))?
        }
        TaskCall::Pause { id } => tasks.pause(&id, true)?,
        TaskCall::Resume { id } => tasks.pause(&id, false)?,
        TaskCall::Retry { id, step, request } => tasks.retry(&id, &step, request)?,
        TaskCall::Show { id } => tasks.show(&id)?,
        TaskCall::List => {
            let tasks = tasks.list()?;
            let summaries: Vec<_> = tasks.iter().map(Task::summary).collect();
            return Ok(json!({"tasks": summaries}));
        }
        TaskCall::Result {
            id,
            step,
            attempt,
            part,
        } => {
            let task = tasks.show(&id)?;
            let attempt = task.attempt(&step, attempt)?;
            let output = match part {
                ResultPart::Value => attempt.value()?,
                ResultPart::Stderr => {
                    let path = attempt
                        .stderr
                        .as_ref()
                        .ok_or_else(|| Fault::Usage("这一步没有 Worker 日志".into()))?;
                    Value::String(fs::read_to_string(path).map_err(runtime)?)
                }
                ResultPart::Artifact => match attempt.request.action {
                    Action::Invoke { .. } | Action::Live { .. } => {
                        jsonio::read_json(&attempt.artifact)?
                    }
                    Action::Worker { .. } | Action::Native { .. } => {
                        Value::String(fs::read_to_string(&attempt.artifact).map_err(runtime)?)
                    }
                },
            };
            return Ok(json!({"attempt": attempt, "output": output}));
        }
    };
    serde_json::to_value(task.view()).map_err(runtime)
}
