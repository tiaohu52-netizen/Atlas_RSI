//! Worker declaration discovery through the existing read-only ping.

use crate::{Args, Fault};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::{collections::BTreeMap, process::Stdio};

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct WorkerInput {
    pub schema: String,
    #[serde(default)]
    pub required: bool,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct WorkerPorts {
    #[serde(default)]
    pub inputs: BTreeMap<String, WorkerInput>,
    pub output: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct WorkerMetadata {
    #[serde(rename = "operation")]
    pub name: String,
    pub mode: Option<String>,
    pub module: String,
    pub blocked: Option<String>,
    pub ports: Option<WorkerPorts>,
    pub effect: Option<String>,
    #[serde(default)]
    pub request: Map<String, Value>,
    pub required: Option<Vec<String>>,
    pub returns: Option<String>,
    pub entry: Option<String>,
    pub port_gap: Option<String>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub goals: Vec<String>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub context: BTreeMap<String,String>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub context_optional: BTreeMap<String,String>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub subject: Option<String>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub source_calls: Option<u64>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub installed_contract: Option<bool>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub evidence_check: Option<String>,
    /// One human sentence saying what the operation does. Optional: without it the
    /// catalog falls back to the declared goal phrases.
    #[serde(skip_serializing_if="Option::is_none")]
    pub description: Option<String>,
    /// The counterexample boundary: when this operation must not be used. Optional.
    #[serde(skip_serializing_if="Option::is_none")]
    pub when_not: Option<String>,
    #[serde(skip_deserializing)]
    pub readout: Option<bool>,
    #[serde(skip_deserializing)]
    pub reset: Option<bool>,
    #[serde(skip_deserializing)]
    pub synthetic: Option<bool>,
    #[serde(skip_deserializing)]
    pub status: String,
}

pub(crate) fn load(args: &Args) -> Result<Value, Fault> {
    call(args,&json!({"op":"ping","inventory":true}))
}

pub(super) fn call(args: &Args, request:&Value) -> Result<Value, Fault> {
    let mut output = Vec::new();
    crate::worker::execute(
        args,
        request,
        &mut output,
        Stdio::null(),
    )
    .map_err(|error| {
        let reason = output
            .split(|byte| *byte == b'\n')
            .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
            .find_map(|row| row.get("error").cloned());
        match reason {
            Some(reason) => Fault::Runtime(format!("{error}: {reason}")),
            None => error,
        }
    })?;
    output
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .find_map(|row| row.get("done").cloned())
        .ok_or_else(|| Fault::Runtime("Worker 缺少发现回执".into()))
}

impl WorkerMetadata {
    pub(crate) fn from_index(done: &Value) -> Result<Vec<Self>, Fault> {
        Self::from_rows(&done["operation_index"])
    }

    pub(super) fn from_rows(value:&Value) -> Result<Vec<Self>, Fault> {
        let rows = value.as_array().ok_or_else(|| {
            Fault::Runtime("Worker 未提供 operation_index，需使用支持端口声明的运行时".into())
        })?;
        rows.iter()
            .map(|row| {
                let mut entry: Self = serde_json::from_value(row["extensions"]["worker"].clone())
                    .map_err(|error| {
                    Fault::Runtime(format!("Worker {} 的声明无效：{error}", row["id"]))
                })?;
                entry.status = row["status"].as_str().unwrap_or("unknown").into();
                entry.readout = row["readout"].as_bool();
                entry.reset = row["reset"].as_bool();
                entry.synthetic = row["synthetic"].as_bool();
                if entry.request.contains_key("op")
                    || entry.ports.as_ref().is_some_and(|ports| {
                        ports
                            .output
                            .as_ref()
                            .is_some_and(|schema| schema.trim().is_empty())
                            || ports.inputs.iter().any(|(field, spec)| {
                                field.trim().is_empty()
                                    || field == "op"
                                    || spec.schema.trim().is_empty()
                                    || entry.request.contains_key(field)
                            })
                    })
                {
                    return Err(Fault::Runtime(format!(
                        "Worker {} 的端口或固定请求字段无效",
                        entry.name
                    )));
                }
                Ok(entry)
            })
            .collect()
    }

    pub(crate) fn request_template(&self) -> Value {
        let mut request = self.request.clone();
        request.insert("op".into(), Value::String(self.name.clone()));
        Value::Object(request)
    }
}
