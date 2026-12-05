//! 请求分派：把一次工具调用变成一次真实动作。

use super::actions::TASK_ACTIONS;

use schemars::JsonSchema;

use super::*;

mod thin;

pub(super) use thin::{arguments_as, precheck_tagged};

#[cfg(test)]
use thin::{accepted, names};

#[derive(Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(super) enum TaskCall {
    Research(ResearchRequest),
    Evolve(crate::agent::evolution::CycleRequest),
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

/// The research entry point without the declarative-program shape: `atlas_research` takes
/// the goal/preset requests only, so a caller that just wants one study does not carry
/// the task program schema.
#[derive(Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(super) enum ResearchCall {
    Research(ResearchRequest),
}

/// The declarative pipeline entry point: the ten task actions of `atlas_task` minus
/// research and evolve.
#[derive(Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(super) enum PipelineCall {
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

/// The cooperative evolution entry point.
#[derive(Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(super) enum EvolveCall {
    Evolve(crate::agent::evolution::CycleRequest),
}

#[derive(Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(super) enum ResultPart {
    #[default]
    Artifact,
    Value,
    Stderr,
}

/// `atlas_task`: the twelve actions, unchanged in name and behaviour.
pub(super) fn task_call(tasks: &Tasks, arguments: Value) -> Result<Value, Fault> {
    let (spec, merged) = envelope::resolve("atlas_task", TASK_ACTIONS, arguments)?;
    let call: TaskCall = envelope::deserialize("atlas_task", spec, merged)?;
    task(tasks, call)
}

pub(super) fn call_research(call: ResearchCall) -> Result<ResearchRequest, Fault> {
    match call {
        ResearchCall::Research(request) => Ok(request),
    }
}

pub(super) fn call_evolve(call: EvolveCall) -> Result<crate::agent::evolution::CycleRequest, Fault> {
    match call {
        EvolveCall::Evolve(request) => Ok(request),
    }
}

pub(super) fn pipeline_task(call: PipelineCall) -> TaskCall {
    match call {
        PipelineCall::Validate { request } => TaskCall::Validate { request },
        PipelineCall::Create { request } => TaskCall::Create { request },
        PipelineCall::Queue { id, step } => TaskCall::Queue { id, step },
        PipelineCall::Run {
            id,
            step,
            next,
            resume,
            parallel,
        } => TaskCall::Run {
            id,
            step,
            next,
            resume,
            parallel,
        },
        PipelineCall::Pause { id } => TaskCall::Pause { id },
        PipelineCall::Resume { id } => TaskCall::Resume { id },
        PipelineCall::Retry { id, step, request } => TaskCall::Retry { id, step, request },
        PipelineCall::Show { id } => TaskCall::Show { id },
        PipelineCall::List => TaskCall::List,
        PipelineCall::Result {
            id,
            step,
            attempt,
            part,
        } => TaskCall::Result {
            id,
            step,
            attempt,
            part,
        },
    }
}

pub(super) fn task(tasks: &Tasks, request: TaskCall) -> Result<Value, Fault> {
    let task = match request {
        TaskCall::Research(request) => research::start(tasks, request)?,
        TaskCall::Evolve(request) => crate::agent::evolution::start(tasks, request)?,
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

#[cfg(test)]
mod tests {
    use super::*;

    use super::actions::{EVOLVE_ACTIONS, LIVE_ACTIONS, PIPELINE_ACTIONS, RESEARCH_ACTIONS};

    /// 契约：工具参数被拒时点名工具、点名缺的字段，并给出该工具公布的字段清单。
    ///
    /// 撤掉 `arguments_as` 的中文拒绝、让它回到 serde 原文，这条测试就红。
    #[test]
    fn a_rejected_call_names_the_tool_the_field_and_the_fields() {
        let error = arguments_as::<WatchArgs>(Tool::AtlasWatch, json!({}))
            .err()
            .expect("缺 id 必须被拒绝");
        let text = error.to_string();
        assert!(text.contains("atlas_watch"), "{text}");
        assert!(text.contains("缺少必填字段 `id`"), "{text}");
        assert!(text.contains("该工具接受的字段：cursor、id"), "{text}");
        assert!(text.contains("必填字段：id"), "{text}");
        assert!(text.contains("可选字段：cursor"), "{text}");
        assert!(text.contains("inputSchema"), "{text}");
        // 不得把 serde 的英文原文透出去。
        assert!(!text.contains("missing field"), "{text}");
        assert!(!text.contains("invalid type"), "{text}");
    }

    /// 契约：参数不是对象时同样点名工具，而不是把 serde 的 invalid type 抛出去。
    #[test]
    fn a_non_object_argument_body_names_the_tool() {
        let error = arguments_as::<WatchArgs>(Tool::AtlasWatch, json!("x"))
            .err()
            .expect("非对象必须被拒绝");
        let text = error.to_string();
        assert!(text.contains("atlas_watch 的参数必须是 JSON 对象"), "{text}");
        assert!(!text.contains("invalid type"), "{text}");
        assert!(text.contains("该工具接受的字段：cursor、id"), "{text}");
    }

    /// 契约：消息里的字段清单与 `GET /api/tools` 公布的 inputSchema 同源，不得漂移。
    ///
    /// 非信封工具逐字段比对编译 schema；信封工具比对动作表，并断言发布 schema
    /// 闭合、per-action 字段机器可读。把任何一个字段从发布面撤掉，这条就红。
    #[test]
    fn the_field_list_matches_the_published_input_schema() {
        let published = definitions();
        let find = |name: &str| -> Value {
            published
                .iter()
                .find(|tool| tool["name"].as_str() == Some(name))
                .unwrap_or_else(|| panic!("{name} 必须出现在 GET /api/tools 的工具定义里"))["inputSchema"]
                .clone()
        };
        let cases: Vec<(&str, (Vec<String>, Vec<String>))> = vec![
            ("atlas_environment", accepted::<EnvironmentArgs>()),
            ("atlas_catalog", accepted::<CatalogArgs>()),
            ("atlas_schema", accepted::<SchemaArgs>()),
            ("atlas_invoke", accepted::<InvokeArgs>()),
            ("atlas_check", accepted::<CheckArgs>()),
            ("atlas_watch", accepted::<WatchArgs>()),
            ("atlas_guide", accepted::<GuideArgs>()),
            ("atlas_doctor", accepted::<DoctorArgs>()),
            ("atlas_focus", accepted::<FocusArgs>()),
            ("atlas_narrate", accepted::<NarrateArgs>()),
        ];
        for (name, (properties, required)) in cases {
            let schema = find(name);
            assert_eq!(
                schema["additionalProperties"],
                json!(false),
                "{name} 必须发布闭合的 inputSchema"
            );
            assert_eq!(
                properties,
                names(schema.get("properties")),
                "{name} 的属性清单必须与发布的 inputSchema 一致"
            );
            assert_eq!(
                required,
                names(schema.get("required")),
                "{name} 的必填清单必须与发布的 inputSchema 一致"
            );
        }
        let envelopes: [(&str, &[envelope::Action]); 5] = [
            ("atlas_task", TASK_ACTIONS),
            ("atlas_live", LIVE_ACTIONS),
            ("atlas_research", RESEARCH_ACTIONS),
            ("atlas_pipeline", PIPELINE_ACTIONS),
            ("atlas_evolve", EVOLVE_ACTIONS),
        ];
        for (name, actions) in envelopes {
            let schema = find(name);
            assert_eq!(
                schema["additionalProperties"],
                json!(false),
                "{name} 必须发布闭合的 inputSchema"
            );
            assert_eq!(
                vec!["action".to_string()],
                names(schema.get("required")),
                "{name} 只把 action 列为必填"
            );
            let mut expected: Vec<String> = vec!["action".to_string(), "arguments".to_string()];
            for action in actions {
                for field in action.required.iter().chain(action.optional.iter()) {
                    let field = field.to_string();
                    if !expected.contains(&field) {
                        expected.push(field);
                    }
                }
            }
            expected.sort();
            let mut published_names = names(schema.get("properties"));
            published_names.sort();
            assert_eq!(
                expected, published_names,
                "{name} 的属性清单必须覆盖每个 action 的字段"
            );
            for action in actions {
                let entry = &schema["x-atlas-actions"][action.name];
                let required: Vec<String> =
                    action.required.iter().map(|field| field.to_string()).collect();
                let optional: Vec<String> =
                    action.optional.iter().map(|field| field.to_string()).collect();
                assert_eq!(
                    required,
                    names(entry.get("required")),
                    "{name}.{} 的必填清单",
                    action.name
                );
                assert_eq!(
                    optional,
                    names(entry.get("optional")),
                    "{name}.{} 的可选清单",
                    action.name
                );
            }
        }
    }

    /// 坏输入在对应类型上求值：`fn` 指针让一张表带住各自的参数类型。
    type Probe = fn(Value) -> Option<Fault>;

    fn refuse(probe: Probe, arguments: Value) -> String {
        probe(arguments).expect("坏输入必须被拒绝").to_string()
    }

    /// serde 英文原文的词表：任何拒绝消息都不得出现。
    const SERDE_ENGLISH: [&str; 8] = [
        "invalid type", "invalid value", "invalid length", "missing field",
        "unknown field", "unknown variant", "expected a", "expected ",
    ];

    /// 拒绝消息的硬口径：点名工具、给出字段清单、不漏 serde 英文原文。
    fn assert_rejected(label: &str, text: &str) {
        assert!(text.contains(label), "必须点名工具：{text}");
        assert!(text.contains("该工具接受的字段"), "必须给出字段清单：{text}");
        assert!(text.contains("完整契约"), "必须指出契约在哪：{text}");
        for word in SERDE_ENGLISH {
            assert!(!text.contains(word), "漏出 {word}：{text}");
        }
    }

    /// 信封拒绝的硬口径：点名工具与 action、给出该 action 的字段、指出契约。
    fn assert_envelope_rejected(label: &str, text: &str) {
        assert!(text.contains(label), "必须点名工具：{text}");
        assert!(text.contains("该 action 的必填字段"), "必须给出该 action 的字段清单：{text}");
        assert!(text.contains("完整契约"), "必须指出契约在哪：{text}");
        for word in SERDE_ENGLISH {
            assert!(!text.contains(word), "漏出 {word}：{text}");
        }
    }

    /// 契约：每一种可达的坏输入都点名工具与字段，且不漏 serde 英文原文。
    #[test]
    fn every_reachable_bad_shape_names_the_field_without_serde_english() {
        let cases: Vec<(&str, Probe, Value, &str)> = vec![
            ("atlas_watch", |args| arguments_as::<WatchArgs>(Tool::AtlasWatch, args).err(), json!({"id": 123}), "字段 `id` 的类型不对：收到整数 123，需要字符串"),
            ("atlas_watch", |args| arguments_as::<WatchArgs>(Tool::AtlasWatch, args).err(), json!({"id": null}), "字段 `id` 的类型不对：收到null，需要字符串"),
            ("atlas_watch", |args| arguments_as::<WatchArgs>(Tool::AtlasWatch, args).err(), json!({"idd": "x"}), "未知字段 `idd`"),
            ("atlas_catalog", |args| arguments_as::<CatalogArgs>(Tool::AtlasCatalog, args).err(), json!({"coverage": "yes"}), "字段 `coverage` 的类型不对：收到字符串 \"yes\"，需要布尔值"),
            ("atlas_catalog", |args| arguments_as::<CatalogArgs>(Tool::AtlasCatalog, args).err(), json!({"coverage": 1}), "字段 `coverage` 的类型不对：收到整数 1，需要布尔值"),
            ("atlas_catalog", |args| arguments_as::<CatalogArgs>(Tool::AtlasCatalog, args).err(), json!({"operation": 123}), "字段 `operation` 的类型不对：收到整数 123，需要字符串 或 null"),
            ("atlas_catalog", |args| arguments_as::<CatalogArgs>(Tool::AtlasCatalog, args).err(), json!({"coverge": true}), "未知字段 `coverge`"),
            ("atlas_schema", |args| arguments_as::<SchemaArgs>(Tool::AtlasSchema, args).err(), json!({"schema": 1}), "字段 `schema` 的类型不对"),
            ("atlas_schema", |args| arguments_as::<SchemaArgs>(Tool::AtlasSchema, args).err(), json!({"schma": "x"}), "未知字段 `schma`"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": []}), "字段 `invocation` 的类型不对：收到数组，需要对象"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {}}), "缺少必填字段 `invocation.operation`"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": 1}}), "字段 `invocation.operation` 的类型不对"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x", "id": 123}}), "字段 `invocation.id` 的类型不对"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x", "inputs": []}}), "字段 `invocation.inputs` 的类型不对：收到数组，需要对象"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x", "inputs": {"a": 1}}}), "字段 `invocation.inputs.a` 的类型不对"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x", "inputs": {"a": {"kind": "bogus"}}}}), "字段 `invocation.inputs.a.kind` 的取值 `bogus` 不在允许范围内"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x", "inputs": {"a": {"kind": "inline"}}}}), "缺少必填字段 `invocation.inputs.a.value`"),
            ("atlas_invoke", |args| arguments_as::<InvokeArgs>(Tool::AtlasInvoke, args).err(), json!({"invocation": {"operation": "x"}, "variant": 1}), "字段 `variant` 的类型不对"),
            ("atlas_check", |args| arguments_as::<CheckArgs>(Tool::AtlasCheck, args).err(), json!({}), "缺少必填字段 `artifact`"),
            ("atlas_check", |args| arguments_as::<CheckArgs>(Tool::AtlasCheck, args).err(), json!({"artifact": {}, "kind": 1}), "字段 `kind` 的类型不对"),
            ("atlas_check", |args| arguments_as::<CheckArgs>(Tool::AtlasCheck, args).err(), json!({"artifact": {}, "store": 5}), "字段 `store` 的类型不对"),
            ("atlas_check", |args| arguments_as::<CheckArgs>(Tool::AtlasCheck, args).err(), json!({"artifact": {}, "bogus": 1}), "未知字段 `bogus`"),
            ("atlas_focus", |args| arguments_as::<FocusArgs>(Tool::AtlasFocus, args).err(), json!({"model": 1}), "字段 `model` 的类型不对"),
            ("atlas_focus", |args| arguments_as::<FocusArgs>(Tool::AtlasFocus, args).err(), json!({"frame": []}), "字段 `frame` 的类型不对：收到数组，需要字符串 或 null"),
            ("atlas_focus", |args| arguments_as::<FocusArgs>(Tool::AtlasFocus, args).err(), json!({"bogus": 1}), "未知字段 `bogus`"),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({}), "缺少必填字段 `card`"),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({"card": "x"}), "字段 `card` 的类型不对：收到字符串 \"x\""),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({"card": {}}), "缺少必填字段 `card.body`"),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({"card": {"subject": "x", "evidence_digest": "d", "precision": "p", "status": "s", "title": "t", "body": "b", "conditions": {"k": 1}}}), "字段 `card.conditions.k` 的类型不对"),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({"card": {"subject": "x", "evidence_digest": "d", "precision": "p", "status": "s", "title": "t", "body": "b", "bogus": 1}}), "未知字段 `card.bogus`"),
            ("atlas_narrate", |args| arguments_as::<NarrateArgs>(Tool::AtlasNarrate, args).err(), json!({"card": {"subject": "x", "evidence_digest": "d", "precision": "p", "status": "s", "title": "t", "body": "b"}, "evidence": 1}), "字段 `evidence` 的类型不对"),
            ("atlas_environment", |args| arguments_as::<EnvironmentArgs>(Tool::AtlasEnvironment, args).err(), json!({"x": 1}), "未知字段 `x`"),
            ("atlas_guide", |args| arguments_as::<GuideArgs>(Tool::AtlasGuide, args).err(), json!({"x": 1}), "未知字段 `x`"),
            ("atlas_doctor", |args| arguments_as::<DoctorArgs>(Tool::AtlasDoctor, args).err(), json!({"x": 1}), "未知字段 `x`"),
        ];
        for (label, probe, arguments, expected) in cases {
            let text = refuse(probe, arguments);
            assert!(text.contains(expected), "缺少「{expected}」：{text}");
            assert_rejected(label, &text);
        }
    }

    /// 契约：拼错/多余的字段被点名拒绝，不再静默忽略。
    #[test]
    fn a_misspelled_field_is_rejected_instead_of_ignored() {
        let text = refuse(|args| arguments_as::<FocusArgs>(Tool::AtlasFocus, args).err(), json!({"bogus": 1}));
        assert!(text.contains("未知字段 `bogus`"), "{text}");
        assert_rejected("atlas_focus", &text);
        let text = refuse(|args| arguments_as::<CatalogArgs>(Tool::AtlasCatalog, args).err(), json!({"coverge": true}));
        assert!(text.contains("未知字段 `coverge`"), "{text}");
        assert_rejected("atlas_catalog", &text);
        let empty: Vec<(&str, Probe)> = vec![
            ("atlas_environment", |args| arguments_as::<EnvironmentArgs>(Tool::AtlasEnvironment, args).err()),
            ("atlas_guide", |args| arguments_as::<GuideArgs>(Tool::AtlasGuide, args).err()),
            ("atlas_doctor", |args| arguments_as::<DoctorArgs>(Tool::AtlasDoctor, args).err()),
        ];
        for (label, probe) in empty {
            let text = refuse(probe, json!({"bogus": 1}));
            assert!(text.contains("未知字段 `bogus`"), "{text}");
            assert_rejected(label, &text);
        }
    }


    /// 契约：serde 的每一种可达形状都被翻成中文，原文不外泄。
    #[test]
    fn describe_translates_every_serde_shape() {
        let cases = [
            ("missing field `id`", "缺少必填字段 `id`"),
            ("unknown field `coverge`, expected one of `operation`, `coverage`", "未知字段 `coverge`"),
            ("unknown variant `bogus`, expected one of `inline`, `artifact`", "未知 action `bogus`"),
            ("duplicate field `id`", "字段 `id` 重复出现"),
            ("invalid type: integer `123`, expected a string", "收到整数 123，需要字符串"),
            ("invalid type: string \"yes\", expected a boolean", "收到字符串 \"yes\"，需要布尔值"),
            ("invalid type: null, expected struct EnvironmentArgs", "收到null，需要对象 EnvironmentArgs"),
            ("invalid type: sequence, expected a map", "收到数组，需要对象"),
            ("invalid type: integer `1`, expected internally tagged enum InputValue", "收到整数 1，需要带 kind 标签的 InputValue 对象"),
            ("invalid type: integer `5`, expected path string", "收到整数 5，需要路径字符串"),
            ("invalid length 0, expected struct CatalogArgs with 4 elements", "长度 0 不对，需要对象 CatalogArgs（4 个字段）"),
            ("invalid type: integer `1`, expected struct NarrationCard", "收到整数 1，需要对象 NarrationCard"),
            ("invalid value: integer `-1`, expected usize", "收到整数 -1"),
        ];
        let banned = [
            "invalid type", "invalid value", "invalid length", "missing field",
            "unknown field", "unknown variant", "expected a", "expected ",
        ];
        for (detail, expected) in cases {
            let text = envelope::describe(detail);
            assert!(text.contains(expected), "{detail} -> {text}");
            for word in banned {
                assert!(!text.contains(word), "{detail} -> {text}");
            }
        }
        // 兜底分支不原样透出 serde 原文。
        let text = envelope::describe("a shape serde has not produced yet");
        assert!(!text.contains("a shape serde has not produced yet"), "{text}");
    }

    /// 正路不受影响：任意 JSON 的 cursor 与合法字段仍被接受。
    #[test]
    fn legal_calls_still_pass_the_precheck() {
        assert!(arguments_as::<WatchArgs>(Tool::AtlasWatch, json!({"id": "x", "cursor": 5})).is_ok());
        assert!(arguments_as::<WatchArgs>(Tool::AtlasWatch, json!({"id": "x", "cursor": {"a": 1}})).is_ok());
        assert!(arguments_as::<CatalogArgs>(Tool::AtlasCatalog, json!({"component": "web"})).is_ok());
        assert!(arguments_as::<CatalogArgs>(Tool::AtlasCatalog, json!({"coverage": true})).is_ok());
        assert!(arguments_as::<EnvironmentArgs>(Tool::AtlasEnvironment, json!({})).is_ok());
        assert!(arguments_as::<FocusArgs>(Tool::AtlasFocus, json!({})).is_ok());
        assert!(arguments_as::<CheckArgs>(Tool::AtlasCheck, json!({"artifact": {"a": 1}, "kind": "x"})).is_ok());
        assert!(arguments_as::<InvokeArgs>(Tool::AtlasInvoke, json!({"invocation": {"operation": "x", "inputs": {"a": {"kind": "artifact", "object": "o", "schema": "s"}}}})).is_ok());
        assert!(arguments_as::<NarrateArgs>(Tool::AtlasNarrate, json!({"card": {"subject": "x", "evidence_digest": "d", "precision": "p", "status": "s", "title": "t", "body": "b", "conditions": {"k": "v"}, "next": "n"}})).is_ok());
    }

    /// 契约：信封的整数字段收到浮点时，消息点名该字段并说明需要整数。
    ///
    /// serde 的类型错误只带取值、不带字段名；信封解包先按编译好的契约预检，
    /// 撤掉那一步预检，这条测试就红。
    #[test]
    fn an_envelope_integer_field_names_the_field_on_a_float() {
        use super::super::actions::PIPELINE_ACTIONS;

        let task = |arguments: Value| -> String {
            let (spec, merged) =
                envelope::resolve("atlas_task", TASK_ACTIONS, arguments).expect("action 必须解出");
            envelope::deserialize::<TaskCall>("atlas_task", spec, merged)
                .err()
                .expect("浮点给整数必须被拒绝")
                .to_string()
        };
        let pipeline = |arguments: Value| -> String {
            let (spec, merged) = envelope::resolve("atlas_pipeline", PIPELINE_ACTIONS, arguments)
                .expect("action 必须解出");
            envelope::deserialize::<PipelineCall>("atlas_pipeline", spec, merged)
                .err()
                .expect("浮点给整数必须被拒绝")
                .to_string()
        };
        let cases: Vec<(&str, String)> = vec![
            (
                "attempt",
                task(json!({"action": "result", "id": "t1", "step": "s1", "attempt": 1.5})),
            ),
            (
                "parallel",
                task(json!({"action": "run", "id": "t1", "parallel": 1.5})),
            ),
            (
                "parallel",
                pipeline(json!({"action": "run", "id": "t1", "parallel": 1.5})),
            ),
        ];
        for (field, text) in cases {
            assert!(
                text.contains(&format!("字段 `{field}`")),
                "必须点名字段 `{field}`：{text}"
            );
            assert!(text.contains("浮点数 1.5"), "必须说明收到的值：{text}");
            assert!(text.contains("整数"), "必须说明该字段需要整数：{text}");
        }
        // 整数本身仍然合法。
        let (spec, merged) = envelope::resolve(
            "atlas_task",
            TASK_ACTIONS,
            json!({"action": "run", "id": "t1", "parallel": 2}),
        )
        .expect("action 必须解出");
        assert!(
            envelope::deserialize::<TaskCall>("atlas_task", spec, merged).is_ok(),
            "整数 parallel 必须仍然合法"
        );
    }

    /// 契约：研究请求联合体的坏参数点名到具体字段或嵌套路径。
    ///
    /// 联合分支把请求体委托给本地引用，信封展开它再逐分支定位。把展开改回
    /// 「遇到 allOf/$ref 就跳过」，这条就红。
    #[test]
    fn a_research_request_names_the_field_inside_the_union() {
        let task = |arguments: Value| -> String {
            let (spec, merged) = envelope::resolve("atlas_task", TASK_ACTIONS, arguments)
                .expect("action 必须解出");
            envelope::deserialize::<TaskCall>("atlas_task", spec, merged)
                .err()
                .expect("坏参数必须被拒绝")
                .to_string()
        };
        let research = |arguments: Value| -> String {
            let (spec, merged) = envelope::resolve("atlas_research", RESEARCH_ACTIONS, arguments)
                .expect("action 必须解出");
            envelope::deserialize::<ResearchCall>("atlas_research", spec, merged)
                .err()
                .expect("坏参数必须被拒绝")
                .to_string()
        };
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "atlas_task",
                task(json!({"action": "research", "goal": 123})),
                "字段 `goal` 的类型不对：收到整数 123，需要字符串",
            ),
            (
                "atlas_research",
                research(json!({"action": "research", "goal": 123})),
                "字段 `goal` 的类型不对：收到整数 123，需要字符串",
            ),
            (
                "atlas_task",
                task(json!({"action": "research", "bogus": 1})),
                "未知字段 `bogus`",
            ),
            (
                "atlas_research",
                research(json!({"action": "research", "bogus": 1})),
                "未知字段 `bogus`",
            ),
        ];
        for (label, text, expected) in cases {
            assert!(text.contains(expected), "缺少「{expected}」：{text}");
            assert_envelope_rejected(label, &text);
        }
    }

    /// 契约：action 存在但类型不对时报类型，不得报缺失。
    ///
    /// 把「取值不是字符串」并回缺失分支，这条就红。
    #[test]
    fn a_non_string_action_names_the_type_it_received() {
        let cases: [(&str, &[envelope::Action], Value, &str); 2] = [
            ("atlas_task", TASK_ACTIONS, json!({"action": 5}), "整数 5"),
            ("atlas_task", TASK_ACTIONS, json!({"action": ["list"]}), "数组"),
        ];
        for (tool, actions, arguments, arrived) in cases {
            let text = envelope::resolve(tool, actions, arguments)
                .err()
                .expect("action 类型不对必须被拒绝")
                .to_string();
            assert!(text.contains("`action` 存在但类型不对"), "{text}");
            assert!(text.contains(&format!("收到{arrived}")), "{text}");
            assert!(text.contains("需要字符串"), "{text}");
            assert!(!text.contains("缺少 action"), "{text}");
        }
    }

    /// 契约：非对象参数体的拒绝同样给出完整契约位置。
    #[test]
    fn a_non_object_body_points_at_the_full_contract() {
        for value in [json!(null), json!([])] {
            let text = refuse(
                |args| arguments_as::<WatchArgs>(Tool::AtlasWatch, args).err(),
                value.clone(),
            );
            assert!(text.contains("完整契约"), "{text}");
            assert_rejected("atlas_watch", &text);
            let envelope_text = envelope::resolve("atlas_task", TASK_ACTIONS, value)
                .err()
                .expect("非对象必须被拒绝")
                .to_string();
            assert!(envelope_text.contains("完整契约"), "{envelope_text}");
            assert!(envelope_text.contains("该工具接受的字段"), "{envelope_text}");
        }
    }
}
