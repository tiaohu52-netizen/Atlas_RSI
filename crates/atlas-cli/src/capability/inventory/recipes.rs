//! Requests for the existing entry points. A recipe never runs its command.

use super::super::worker_inventory::WorkerMetadata;
use crate::{jsonio, Args, Fault};
use atlas_assembly::{InputValue, Invocation, Operation};
use atlas_backend::{BackendCapability, BackendManifest};
use serde::Serialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

fn output_address(path: &Path) -> Result<std::path::PathBuf, Fault> {
    use std::path::Component;
    let mut resolved = std::env::current_dir().map_err(|e| Fault::Runtime(e.to_string()))?;
    for part in path.components() {
        match part {
            Component::CurDir => continue,
            Component::ParentDir => { resolved.pop(); }
            _ => resolved.push(part.as_os_str()),
        }
        if resolved.exists() {
            resolved = std::fs::canonicalize(&resolved).map_err(|e| Fault::Runtime(e.to_string()))?;
        }
    }
    Ok(resolved)
}

#[derive(Clone, Serialize)]
pub(super) struct Call {
    argv: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request: Option<Value>,
    required: Vec<String>,
    missing: Vec<String>,
    conditions: Value,
    #[serde(skip)]
    fixed: Vec<(String, Value)>,
    #[serde(skip)]
    request_arg: Option<usize>,
}

impl Call {
    pub(super) fn bare(args: Vec<String>) -> Self {
        let mut argv = vec!["atlas".into()];
        argv.extend(args);
        Self {
            argv,
            request: None,
            required: Vec::new(),
            missing: Vec::new(),
            conditions: json!({"execution":"explicit"}),
            fixed: Vec::new(),
            request_arg: None,
        }
    }

    pub(super) fn file(
        args: &[&str],
        request: Value,
        required: Vec<String>,
        conditions: Value,
    ) -> Self {
        let mut call = Self::bare(args.iter().map(|arg| (*arg).into()).collect());
        call.request_arg = Some(call.argv.len());
        call.argv.push("request.json".into());
        call.request = Some(request);
        call.required = required;
        call.conditions = conditions;
        call.conditions["execution"] = json!("explicit");
        call.update_missing();
        call
    }

    fn update_missing(&mut self) {
        if let Some(request) = &self.request {
            self.missing = self
                .required
                .iter()
                .filter(|path| {
                    request.pointer(path).map_or(true, |value| {
                        value.is_null()
                            || value.as_str().is_some_and(|text| text.trim().is_empty())
                            || value.get("kind").and_then(Value::as_str) == Some("missing")
                    })
                })
                .cloned()
                .collect();
        }
    }

    pub(super) fn fix(&mut self, path: &str, value: Value) {
        self.fixed.push((path.into(), value));
    }

    fn flag(&mut self, name: &str, value: Option<&str>) {
        if let Some(value) = value {
            self.argv.extend([format!("--{name}"), value.into()]);
        }
    }

    pub(super) fn prepare(&self, args: &Args) -> Result<Self, Fault> {
        let mut report = self.clone();
        if let Some(path) = args.flag("request") {
            let position = self
                .request_arg
                .ok_or_else(|| Fault::Usage("该入口不使用 JSON 请求".into()))?;
            let request: Value = jsonio::read_json(path)?;
            if !request.is_object() {
                return Err(Fault::Usage("调用请求须为 JSON 对象".into()));
            }
            for (pointer, expected) in &self.fixed {
                if request.pointer(pointer) != Some(expected) {
                    return Err(Fault::Usage(format!(
                        "请求 {pointer} 必须与所选声明一致：{expected}"
                    )));
                }
            }
            report.request = Some(request);
            report.argv[position] = path.into();
            report.update_missing();
        }
        if let Some(path) = args.flag("write-request") {
            let position = self
                .request_arg
                .ok_or_else(|| Fault::Usage("该入口不使用 JSON 请求".into()))?;
            if let Some(out) = args.flag("out") {
                let request_path = output_address(Path::new(path))?;
                let report_path = output_address(Path::new(out))?;
                if request_path == report_path || cfg!(windows) && request_path.to_string_lossy()
                        .eq_ignore_ascii_case(&report_path.to_string_lossy()) {
                    return Err(Fault::Usage("--out 与 --write-request 需要不同文件".into()));
                }
            }
            jsonio::write_json(path, &report.request)?;
            report.argv[position] = path.into();
        }
        Ok(report)
    }
}

pub(super) fn pointer_token(name: &str) -> String {
    name.replace('~', "~0").replace('/', "~1")
}

fn missing_input(schema: &str) -> InputValue {
    InputValue::Missing {
        schema: schema.into(),
        reason: "由调用方绑定符合该端口契约的值".into(),
    }
}

pub(super) fn operation(operation: &Operation) -> Call {
    let inputs = operation
        .inputs
        .iter()
        .filter(|port| port.required)
        .map(|port| (port.name.clone(), missing_input(&port.schema)))
        .collect();
    let invocation = Invocation {
        operation: operation.id.clone(),
        inputs,
        id: None,
    };
    let required = operation
        .inputs
        .iter()
        .filter(|port| port.required)
        .map(|port| format!("/inputs/{}", pointer_token(&port.name)))
        .collect();
    let mut call = Call::file(
        &["component", "invoke"],
        json!(invocation),
        required,
        json!({
            "availability":operation.availability, "missing_component":operation.missing,
            "read_only":operation.read_only, "deterministic":operation.deterministic,
            "constraints":operation.constraints, "artifact_store":"需要时指定 --store",
        }),
    );
    call.fix("/operation", json!(operation.id));
    call
}

fn worker_required(worker: &WorkerMetadata) -> Vec<String> {
    let mut fields: Vec<_> = worker.required.iter().flatten().cloned().collect();
    if let Some(ports) = &worker.ports {
        fields.extend(
            ports
                .inputs
                .iter()
                .filter(|(_, spec)| spec.required)
                .map(|(name, _)| name.clone()),
        );
    }
    fields.sort();
    fields.dedup();
    fields
}

pub(super) fn worker(worker: &WorkerMetadata, args: &Args) -> Call {
    let mut call = match worker.entry.as_deref() {
        Some("live") => Call::file(
            &["agent", "live"],
            json!({}),
            vec!["/action".into()],
            json!({"resident_session":"需要 atlas workspace 及其任务根；具体请求见 atlas agent environment --json"}),
        ),
        Some("backend") => return backend_request(None, None, None, None),
        _ => {
            let mut request = worker.request_template();
            let fields = worker_required(worker);
            if let Some(body) = request.as_object_mut() {
                for field in &fields {
                    body.entry(field.clone()).or_insert(Value::Null);
                }
            }
            let mut call = Call::file(
                &["worker", "--request-file"],
                request,
                fields
                    .iter()
                    .map(|name| format!("/{}", pointer_token(name)))
                    .collect(),
                json!({"status":worker.status, "effect":worker.effect,
                       "blocked":worker.blocked, "requires_worker_runtime":true,
                       "request_fields_declared":worker.required.is_some() || worker.ports.is_some(),
                       "additional_context":"由方法声明或判断模型、行集、设备、运行方式及预算"}),
            );
            for (field, value) in worker.request_template().as_object().into_iter().flatten() {
                call.fix(&format!("/{}", pointer_token(field)), value.clone());
            }
            call
        }
    };
    if worker.entry.is_none() {
        call.flag("worker", args.flag("worker"));
        call.flag("python", args.flag("python"));
    }
    call
}

pub(super) fn worker_step(worker: &WorkerMetadata, args: &Args) -> Value {
    let mut request = worker.request_template();
    let mut bindings = BTreeMap::new();
    if let Some(ports) = &worker.ports {
        for (field, port) in &ports.inputs {
            if port.required {
                bindings.insert(field.clone(), missing_input(&port.schema));
            }
        }
    }
    if let Some(body) = request.as_object_mut() {
        for field in worker_required(worker) {
            if !bindings.contains_key(&field) {
                body.entry(field).or_insert(Value::Null);
            }
        }
    }
    let options: BTreeMap<_, _> = ["worker", "python"]
        .into_iter()
        .filter_map(|flag| args.flag(flag).map(|value| (flag, value)))
        .collect();
    json!({
        "id":worker.name, "kind":"worker", "request":request, "bindings":bindings, "options":options,
        "output_schema":worker.ports.as_ref().and_then(|ports| ports.output.as_deref()),
    })
}

pub(super) fn projection(name: &str, declaration: &Value, args: &Args) -> (Call, Value) {
    let metadata = &declaration["declaration"];
    let mut required = vec![
        "/model".into(),
        "/consumers/projected/source".into(),
        "/consumers/projected/path".into(),
    ];
    let mut options = serde_json::Map::new();
    for field in metadata["required_options"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        options.insert(field.to_owned(), Value::Null);
        required.push(format!(
            "/consumers/projected/project/options/{}",
            pointer_token(field)
        ));
    }
    let consumer = json!({
        "module":"", "source":null, "path":null,
        "project":{"name":name,"options":options},
    });
    let request = json!({
        "op":"forward_observe", "model":null, "kwargs":null, "consumers":{"projected":consumer},
    });
    let mut call = Call::file(
        &["worker", "--request-file"],
        request,
        required,
        json!({"effect":"read", "status":declaration["status"], "reason":declaration["reason"],
               "model_call":"按模型接口填写 args / kwargs 或 input_ids，并选择实际的张量位置",
               "result_pointer":"/done/output/value/consumers/projected/projection"}),
    );
    call.fix("/op", json!("forward_observe"));
    call.fix("/consumers/projected/project/name", json!(name));
    call.flag("worker", args.flag("worker"));
    call.flag("python", args.flag("python"));
    let view = match metadata["output_schema"]
        .as_str()
        .filter(|schema| !schema.trim().is_empty())
    {
        Some(schema) => json!({"schema":schema, "consumer":consumer, "pointer":"/projection"}),
        None => Value::Null,
    };
    (call, view)
}

pub(super) fn model(name: &str, declaration: &Value, args: &Args, api: bool) -> Call {
    let mut fields: Vec<_> = declaration["required"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if api && !fields.contains(&"out") {
        fields.push("out");
    }
    let request = Value::Object(
        fields
            .iter()
            .map(|field| ((*field).to_string(), Value::Null))
            .collect(),
    );
    let mut call = Call::file(
        &["model", name, "--json-file"],
        request,
        fields
            .iter()
            .map(|field| format!("/{}", pointer_token(field)))
            .collect(),
        json!({"blocked":declaration["blocked"],"requires_worker_runtime":true,"effect":null}),
    );
    call.flag("worker", args.flag("worker"));
    call.flag("python", args.flag("python"));
    call
}

pub(super) fn backend(
    manifest: &BackendManifest,
    capability: &BackendCapability,
    dir: Option<&Path>,
) -> Call {
    backend_request(Some(manifest), Some(capability), None, dir)
}

pub(super) fn backend_request(
    manifest: Option<&BackendManifest>,
    capability: Option<&BackendCapability>,
    quantity: Option<&str>,
    dir: Option<&Path>,
) -> Call {
    let quantity = capability.map(|spec| spec.quantity.as_str()).or(quantity);
    let pathway = capability
        .and_then(|spec| (spec.pathways.len() == 1).then(|| spec.pathways[0].as_str()))
        .unwrap_or("");
    let unit = capability.and_then(|spec| (spec.units.len() == 1).then(|| &spec.units[0]));
    let backend = manifest.map(|manifest| manifest.id.as_str()).unwrap_or("");
    let mut request = json!({
        "schema":atlas_backend::SCHEMA_BACKEND_REQUEST, "backend":backend,
        "model":{"id":null}, "quantity":quantity, "pathway":pathway,
        "unit":unit, "params":{},
    });
    let mut required = vec!["/model/id".into(), "/quantity".into()];
    if let Some(capability) = capability {
        for parameter in &capability.required_parameters {
            request["params"][parameter] = Value::Null;
            required.push(format!("/params/{}", pointer_token(parameter)));
        }
        if capability.pathways.len() > 1 {
            required.push("/pathway".into());
        }
    }
    let corpus_selectors = capability
        .map(|spec| spec.corpora.as_slice())
        .filter(|selectors| !selectors.is_empty())
        .or_else(|| manifest.map(|manifest| manifest.corpora.as_slice()))
        .unwrap_or_default();
    if !corpus_selectors.is_empty() {
        request["corpus"] = json!({"id":null});
        required.push("/corpus/id".into());
    }
    let mut call = Call::file(
        &["backend", "run", "--request"],
        request,
        required,
        json!({
            "manifest_availability":manifest.and_then(|m| m.available), "external_effect":"由选定后端声明和调用方决定",
            "preflight":"可将 argv 的 run 改成 resolve 核对对象、通路与参数",
            "capability":capability, "model_constraints":manifest.map(|m| &m.models),
            "corpus_constraints":manifest.map(|m| &m.corpora),
        }),
    );
    call.fix("/schema", json!(atlas_backend::SCHEMA_BACKEND_REQUEST));
    if let Some(quantity) = quantity {
        call.fix("/quantity", json!(quantity));
    }
    if !backend.is_empty() {
        call.flag("backend", Some(backend));
        call.fix("/backend", json!(backend));
    }
    call.flag("dir", dir.and_then(Path::to_str));
    call
}
