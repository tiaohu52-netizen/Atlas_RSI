//! Tools share the CLI's catalog, task store, and verifier.
//!
//! 根只留 MCP 服务的形状：服务本身与它对外的名字。
//! 工具目录、参数、信封动作表与请求分派各自成文件。

mod actions;
mod arguments;
mod catalog;
mod coverage;
mod dispatch;
mod doctor;
mod envelope;
mod focus;

pub(in crate::agent) use catalog::definitions;

use actions::{EVOLVE_ACTIONS, LIVE_ACTIONS, PIPELINE_ACTIONS, RESEARCH_ACTIONS};
use arguments::{
    CatalogArgs, CheckArgs, DoctorArgs, EnvironmentArgs, FocusArgs, GuideArgs, InvokeArgs,
    NarrateArgs, SchemaArgs, WatchArgs,
};
use catalog::{schema, Tool};
use dispatch::{
    arguments_as, call_evolve, call_research, pipeline_task, task, task_call, EvolveCall,
    PipelineCall, ResearchCall, TaskCall,
};

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use atlas_assembly::Invocation;
use schemars::JsonSchema;
use serde::{de::DeserializeOwned, Deserialize};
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

/// What an external agent is told at `initialize`. Keep it short enough to be read,
/// long enough to prevent the three expensive mistakes (no self-check, goal-blind
/// retrieval, mean NLL as a verdict).
pub(in crate::agent::serve) const INSTRUCTIONS: &str = "Atlas MCP 面（atlas agent serve）。推荐顺序：先自检，再发现，再执行，最后复核。\n\
1) 先自检：atlas_doctor（无入参）返回 worker 解释器解析、已注册后端、worker 操作目录、目录/注册表/端口自检结果与已知缺口；atlas_guide 返回路线表与可靠性规则。\n\
2) 再发现：atlas_catalog（component=\"worker\" 列出 worker.* 操作；coverage=true 给出全量清单与 worker.goal_index）。按目标检索 worker 操作要用 goals 字段：goals 是检索用的目标短语，description 是一句话说明，when_not 是反例边界。\n\
3) 再执行：atlas_research（只跑一次研究）、atlas_pipeline（声明式多步任务）、atlas_evolve（协同权重演化）、atlas_invoke（单次类型化操作）、atlas_live（驻留会话逐 token 观测与编辑）、atlas_check（复核产物与回执）、atlas_watch（只读事件流）。atlas_task 的 12 个 action 全部保留可用，但 research/pipeline/evolve 已分别由 atlas_research / atlas_pipeline / atlas_evolve 取代。\n\
4) 工具参数是薄信封：action 决定做什么，其余字段是该 action 的参数（可平铺在顶层，也可放进 arguments）。完整契约用 atlas_schema 取；参数不合法时错误会点名缺哪个字段并给出合法样例。\n\
5) 可靠性规则（不可折叠）：\n\
   - 不得把 mean token NLL 当作结论。NLL 只能作为 L1 读数之一；裁定需要参照与校准（foundry.calibrate_judge / foundry.measure_killrate / predictive_uncertainty.calibration），未校准必须 undetermined。\n\
   - missing / needs_backend / undetermined 不是失败，但也不是结论：原样转述，不要折成 0、false 或\"通过\"。\n\
   - 证据层级隔离（P0–P4）：P3 浮点数值与 P4 统计抽样只能提议/验证，不能冒充 P0/P1/P2 定理证书。\n\
   - 叙述卡（atlas_narrate）必须绑定真实证据摘要；宿主核对证据字节后才标 verified，没有证据就保持未验证。";

#[derive(Deserialize)]
pub(in crate::agent) struct ToolCall {
    name: Tool,
    #[serde(default = "empty_object")]
    arguments: Value,
}

fn empty_object() -> Value {
    json!({})
}

impl ToolCall {
    /// 读出 `tools/call` 的 `params`：工具名与该次调用的参数体。
    ///
    /// 拒绝走 JSON-RPC 的 `-32602`：客户端请求了服务端没有公布的工具，这不是一次
    /// 执行结果；`id` 原样回填，连接本身没有故障。文案点名工具或参数形状，并
    /// 列出全部可用工具，serde 的英文原文不外泄。
    pub(in crate::agent) fn parse(params: &Value) -> Result<Self, String> {
        let Some(fields) = params.as_object() else {
            return Err(format!(
                "tools/call 的 params 必须是 JSON 对象，收到：{}。需要字段：name（tools/list 公布的工具名之一）与 arguments（对象，可省略）",
                received(params)
            ));
        };
        let name = match fields.get("name") {
            Some(Value::String(name)) => name,
            Some(other) => {
                return Err(format!(
                    "tools/call 的 params.name 必须是被引号包住的字符串，收到：{}。可用工具：{}",
                    received(other),
                    tool_names()
                ))
            }
            None => {
                return Err(format!(
                    "tools/call 的 params 缺少必填字段 name。可用工具：{}",
                    tool_names()
                ))
            }
        };
        let tool = match serde_json::from_value::<Tool>(Value::String(name.clone())) {
            Ok(tool) => tool,
            Err(_) => {
                return Err(format!(
                    "未知工具 `{name}`。可用工具：{}。完整契约：tools/list 里该工具的 inputSchema 与 atlas_schema 公布的契约",
                    tool_names()
                ))
            }
        };
        let arguments = match fields.get("arguments") {
            Some(arguments) => arguments.clone(),
            None => empty_object(),
        };
        Ok(Self { name: tool, arguments })
    }
}

/// 全部工具名，与 `definitions()` 发布的名字同源。
fn tool_names() -> String {
    definitions()
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect::<Vec<_>>()
        .join("、")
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
                arguments_as::<EnvironmentArgs>(call.name, arguments)?;
                Ok(environment::manifest(&self.tasks.root, self.workspace))
            }
            Tool::AtlasCatalog => {
                let args: CatalogArgs = arguments_as(call.name, arguments)?;
                if args.coverage {
                    if args.operation.is_some()
                        || args.component.is_some()
                        || args.output_schema.is_some()
                    {
                        return Err(Fault::Usage("完整能力清单不接受单项过滤".into()));
                    }
                    let invoker = self.invoker()?;
                    return match invoker.catalog() {
                        Ok(catalog) => coverage::inventory(catalog),
                        // worker 登记失败只影响目录里的 worker.* 部分：native 契约仍然
                        // 可读。报告退回基础目录，让 worker 段自己报 needs_backend 与原因；
                        // 整份置空会把仍然可读的 native 契约也说成「读不出来」。
                        Err(_) => coverage::inventory(invoker.base_catalog()),
                    };
                }
                self.catalog(
                    args.operation.as_deref(),
                    args.component.as_deref(),
                    args.output_schema.as_deref(),
                )
            }
            Tool::AtlasSchema => {
                let args: SchemaArgs = arguments_as(call.name, arguments)?;
                schema(args.schema.as_deref())
            }
            Tool::AtlasInvoke => {
                let args: InvokeArgs = arguments_as(call.name, arguments)?;
                let result = self.invoker()?.call(
                    &args.invocation,
                    args.variant.as_deref(),
                    &BTreeMap::new(),
                )?;
                serde_json::to_value(result).map_err(runtime)
            }
            Tool::AtlasTask => task_call(self.tasks, arguments),
            Tool::AtlasLive => {
                let (spec, merged) = envelope::resolve("atlas_live", LIVE_ACTIONS, arguments)?;
                let request: LiveCall = envelope::deserialize("atlas_live", spec, merged)?;
                match live {
                    Some(host) => host.call(request),
                    None => local_host::call(&self.tasks.root, &request),
                }
            }
            Tool::AtlasCheck => {
                let args: CheckArgs = arguments_as(call.name, arguments)?;
                let (_, report) = crate::commands::check_document(
                    &args.artifact,
                    args.kind.as_deref(),
                    Some(args.store.as_deref().unwrap_or(&self.store)),
                )?;
                serde_json::to_value(report).map_err(runtime)
            }
            Tool::AtlasWatch => {
                let args: WatchArgs = arguments_as(call.name, arguments)?;
                super::super::watch::snapshot(self.tasks, &args.id, args.cursor)
            }
            Tool::AtlasGuide => {
                arguments_as::<GuideArgs>(call.name, arguments)?;
                Ok(self.guide())
            }
            Tool::AtlasDoctor => {
                arguments_as::<DoctorArgs>(call.name, arguments)?;
                doctor::report(self)
            }
            Tool::AtlasFocus => {
                let args: FocusArgs = arguments_as(call.name, arguments)?;
                focus::apply(&args)
            }
            Tool::AtlasNarrate => {
                let args: NarrateArgs = arguments_as(call.name, arguments)?;
                self.narrate(args)
            }
            Tool::AtlasResearch => {
                if arguments.get("steps").is_some() || arguments.get("solve").is_some() {
                    return Err(Fault::Usage(
                        "程序式研究请求（steps/solve）请用 atlas_pipeline；atlas_research 只接研究目标请求"
                            .into(),
                    ));
                }
                let (spec, merged) = envelope::resolve("atlas_research", RESEARCH_ACTIONS, arguments)?;
                if merged.get("steps").is_some() || merged.get("solve").is_some() {
                    return Err(Fault::Usage(
                        "程序式研究请求（steps/solve）请用 atlas_pipeline；atlas_research 只接研究目标请求"
                            .into(),
                    ));
                }
                let call: ResearchCall = envelope::deserialize("atlas_research", spec, merged)?;
                task(self.tasks, TaskCall::Research(call_research(call)?))
            }
            Tool::AtlasPipeline => {
                let (spec, merged) = envelope::resolve("atlas_pipeline", PIPELINE_ACTIONS, arguments)?;
                let call: PipelineCall = envelope::deserialize("atlas_pipeline", spec, merged)?;
                task(self.tasks, pipeline_task(call))
            }
            Tool::AtlasEvolve => {
                let (spec, merged) = envelope::resolve("atlas_evolve", EVOLVE_ACTIONS, arguments)?;
                let call: EvolveCall = envelope::deserialize("atlas_evolve", spec, merged)?;
                task(self.tasks, TaskCall::Evolve(call_evolve(call)?))
            }
        }
    }

    /// Route table plus the rules an external agent must not fold.
    fn guide(&self) -> Value {
        let mut doc = environment::workflow_guide(&self.tasks.root, self.workspace);
        doc["first_step"] = json!("atlas_doctor");
        doc["reliability_rules"] = json!([
            "先调 atlas_doctor 确认 worker/后端/可前向模型，再挑操作；缺 worker 或后端时如实报 missing / needs_backend。",
            "不得把 mean token NLL 当作结论：NLL 只能作为 L1 读数之一；裁定需要参照与校准（foundry.calibrate_judge / foundry.measure_killrate / predictive_uncertainty.calibration），未校准必须 undetermined。",
            "missing / needs_backend / undetermined 不是失败，但也不是结论：原样转述，不要折成 0、false 或通过。",
            "按目标检索 worker 操作用 goals 字段（atlas_catalog{component:\"worker\"} 或 coverage 的 worker.goal_index），description 只是一句话说明，when_not 是反例边界。",
            "证据层级隔离（P0–P4）：P3 浮点数值与 P4 统计抽样只能提议/验证，不能冒充 P0/P1/P2 定理证书。",
            "叙述卡必须绑定真实证据摘要；宿主核对证据字节后才标 verified，没有证据就保持未验证。"
        ]);
        doc["mcp_tools"] = json!(definitions()
            .into_iter()
            .map(|tool| tool["name"].clone())
            .collect::<Vec<_>>());
        doc
    }

    fn narrate(&self, args: NarrateArgs) -> Result<Value, Fault> {
        let card = args.card;
        let digest = atlas_core::dynamics::EvidenceDigest::parse(&card.evidence_digest)
            .map_err(Fault::Usage)?;
        let precision: atlas_core::dynamics::NarrationPrecision =
            serde_json::from_value(Value::String(card.precision.clone()))
                .map_err(|error| Fault::Usage(format!("precision 无效：{error}")))?;
        let status: atlas_core::dynamics::NarrationStatus =
            serde_json::from_value(Value::String(card.status.clone()))
                .map_err(|error| Fault::Usage(format!("status 无效：{error}")))?;
        // The caller never decides whether a card is verified: the host checks the bytes.
        let reading = atlas_core::dynamics::NarrationReading {
            subject: card.subject,
            evidence_digest: digest,
            precision,
            status,
            title: card.title,
            body: card.body,
            conditions: card.conditions,
            next: card.next,
            verified: false,
            verification: None,
        };
        if let Err(errors) = reading.validate() {
            return Err(Fault::Usage(errors.join("；")));
        }
        let evidence = args.evidence.map(|path| {
            fs::canonicalize(&path)
                .map(|value| value.to_string_lossy().into_owned())
                .unwrap_or(path)
        });
        let submission = atlas_core::dynamics::NarrationSubmission {
            narration: reading,
            evidence,
        };
        if local_host::address(&self.tasks.root).is_none() {
            return Ok(json!({
                "status": "needs_backend",
                "submitted": false,
                "verified": false,
                "reason": "该任务根没有运行中的 Atlas 工作台；用 atlas workspace --root <同一目录> 启动后再提交",
                "card": submission.narration,
            }));
        }
        let response: Value =
            local_host::post(&self.tasks.root, "/api/narration", &submission)?;
        Ok(response)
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
                self.invoker()?.worker_catalog()?
            } else {
                self.invoker()?.base_catalog()
            };
            let entry = catalog
                .operation(id)
                .ok_or_else(|| Fault::Usage(format!("找不到操作 {id}")))?;
            Ok(json!({"operation":entry,"variants":catalog.variants(id)}))
        } else if component.is_some() || output.is_some() {
            if use_worker || (component.is_none() && output.is_some()) {
                let matches = self
                    .invoker()?
                    .worker_catalog()?
                    .matching_operations(component, output);
                return Ok(json!({"operations": matches}));
            }
            let native_matches = self
                .invoker()?
                .base_catalog()
                .matching_operations(component, output);
            Ok(json!({"operations": native_matches}))
        } else {
            Ok(self.invoker()?.catalog()?.manifest())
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
    let invoker = service.invoker()?;
    match invoker.catalog() {
        Ok(catalog) => coverage::inventory(catalog),
        // 与 MCP 的 atlas_catalog 同一口径：worker 登记失败只影响 worker.* 部分，
        // 报告退回基础目录并让 worker 段自己报 needs_backend 与原因。
        Err(_) => coverage::inventory(invoker.base_catalog()),
    }
}

/// 收到的值，按中文读法说：类型加字面量（超长字符串只留前 80 个字符）。
pub(super) fn received(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(flag) => format!("布尔值 {flag}"),
        Value::Number(number) if number.is_f64() => format!("浮点数 {number}"),
        Value::Number(number) => format!("整数 {number}"),
        Value::String(text) => format!("字符串 \"{}\"", brief(text)),
        Value::Array(_) => "数组".to_string(),
        Value::Object(_) => "对象".to_string(),
    }
}

/// 超长字符串只留前 80 个字符：消息要点名，不搬运整段载荷。
fn brief(text: &str) -> String {
    if text.chars().count() <= 80 {
        return text.to_string();
    }
    let head: String = text.chars().take(80).collect();
    format!("{head}…")
}

/// 中文列举：空清单写「无」，否则用顿号连接。
pub(super) fn listed(names: &[String]) -> String {
    if names.is_empty() {
        "无".to_string()
    } else {
        names.join("、")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 契约：未知工具名点名可用工具，不漏 serde 的 variant 英文。
    #[test]
    fn an_unknown_tool_name_names_the_tools_instead_of_the_variant() {
        let detail = ToolCall::parse(&json!({"name": "atlas_bogus", "arguments": {}}))
            .err()
            .expect("未知工具名必须被拒绝");
        assert!(detail.contains("未知工具 `atlas_bogus`"), "{detail}");
        for name in ["atlas_doctor", "atlas_task", "atlas_research"] {
            assert!(detail.contains(name), "必须列出可用工具：{detail}");
        }
        for word in ["unknown variant", "expected one of", "expected "] {
            assert!(!detail.contains(word), "不得漏出 serde 英文：{detail}");
        }
    }

    /// 契约：params 形状不对时点名缺的字段或收到的类型。
    #[test]
    fn a_call_that_is_not_a_call_names_the_shape() {
        let missing = ToolCall::parse(&json!({"arguments": {}}))
            .err()
            .expect("缺 name 必须被拒绝");
        assert!(missing.contains("缺少必填字段 name"), "{missing}");
        let typed = ToolCall::parse(&json!({"name": 5}))
            .err()
            .expect("name 类型不对必须被拒绝");
        assert!(typed.contains("params.name 必须是被引号包住的字符串"), "{typed}");
        assert!(typed.contains("收到：整数 5"), "{typed}");
        let not_object = ToolCall::parse(&json!(null))
            .err()
            .expect("非对象 params 必须被拒绝");
        assert!(not_object.contains("params 必须是 JSON 对象"), "{not_object}");
        for word in ["invalid type", "expected "] {
            assert!(!typed.contains(word), "{typed}");
            assert!(!not_object.contains(word), "{not_object}");
        }
    }

    /// 契约：省略 arguments 时按空对象处理，与 ToolCall 的默认一致。
    #[test]
    fn the_arguments_field_keeps_its_default() {
        let call = ToolCall::parse(&json!({"name": "atlas_guide"})).expect("省略 arguments 合法");
        assert!(
            call.arguments.as_object().is_some_and(|map| map.is_empty()),
            "{:?}",
            call.arguments
        );
    }
}
