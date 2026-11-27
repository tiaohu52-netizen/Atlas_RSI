//! Dynamic `ComponentAdapter` wrapping declared Python Worker operations.
//!
//! Keeps Python Worker discovery flexible (new `worker_op_<op>.py` or entry points
//! require no Rust recompilation) while allowing Rust `Catalog`, `capability`, and
//! `SharedPlan` to inspect ports, plan routes, and invoke them seamlessly through
//! a shared `WorkerExecutor`.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::adapters::adapter::{failure, operation, ComponentAdapter};
use crate::shared_plan::{SharedWorkerExecutor, WorkerCall};
use crate::{Availability, Component, Operation, OperationResult, Port, ResultStatus, TypedValue};

/// Metadata describing a single Worker operation or mode exposed to the Rust `Catalog`.
#[derive(Clone, Debug)]
pub struct WorkerOperationSpec {
    /// Catalog operation ID (e.g. `worker.specimen_bridge` or `worker.specimen_bridge.to_parametric`).
    pub id: String,
    /// Underlying Python Worker `op` name (e.g. `specimen_bridge`).
    pub worker_op: String,
    /// Optional fixed request discriminator fields (for `worker_mode` entries).
    pub fixed_request: BTreeMap<String, Value>,
    /// Declared typed input ports.
    pub inputs: Vec<Port>,
    /// Declared output contract schema.
    pub output_schema: String,
    /// Human-readable description or goal summary.
    pub description: String,
    /// True when the operation has `effect` in `read` / `pure`.
    pub read_only: bool,
    /// True when the operation is declared deterministic (`pure` or explicit deterministic flag).
    pub deterministic: bool,
    /// Unavailability reason if the Worker op is blocked/unavailable.
    pub missing: Option<String>,
}

/// Adapter registering one or more `WorkerOperationSpec` entries under component `worker`.
pub struct WorkerOperationAdapter {
    specs: BTreeMap<String, WorkerOperationSpec>,
    executor: SharedWorkerExecutor,
}

impl WorkerOperationAdapter {
    /// Construct a new adapter from discovered Worker specs and a live executor bridge.
    pub fn new(specs: Vec<WorkerOperationSpec>, executor: SharedWorkerExecutor) -> Self {
        let mut by_id = BTreeMap::new();
        for spec in specs {
            by_id.insert(spec.id.clone(), spec);
        }
        Self {
            specs: by_id,
            executor,
        }
    }
}

impl ComponentAdapter for WorkerOperationAdapter {
    fn component(&self) -> Component {
        let operations = self
            .specs
            .values()
            .map(|spec| {
                let (_, op_name) = spec.id.split_once('.').unwrap_or(("worker", &spec.id));
                let (inputs, fixed_request) = if spec.inputs.is_empty() {
                    let request = spec
                        .fixed_request
                        .iter()
                        .map(|(key, value)| format!("{key}={value}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    (
                        vec![Port {
                            name: "request".into(),
                            schema: "application/json".into(),
                            description: "Worker JSON request fields".into(),
                            required: false,
                        }],
                        request,
                    )
                } else {
                    (spec.inputs.clone(), String::new())
                };
                let description = if fixed_request.is_empty() {
                    spec.description.clone()
                } else {
                    format!("{}; {}", spec.description, fixed_request)
                };
                let inputs_owned: Vec<(&str, &str, &str)> = inputs
                    .iter()
                    .map(|p| (p.name.as_str(), p.schema.as_str(), p.description.as_str()))
                    .collect();
                let mut op = operation(
                    "worker",
                    op_name,
                    &inputs_owned,
                    ("output", &spec.output_schema, &description),
                    spec.read_only,
                    spec.missing.as_deref(),
                );
                op.deterministic = spec.deterministic;
                op.inputs = inputs;
                if spec.missing.is_some() {
                    op.availability = Availability::Unavailable;
                }
                op
            })
            .collect();
        Component {
            id: "worker".into(),
            version: "1".into(),
            operations,
            non_authorities: vec![
                "Worker operations execute through the configured Python runtime and are bounded by declared ports and precision tiers.".into(),
            ],
        }
    }

    fn invoke(
        &self,
        op: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let Some(spec) = self.specs.get(&op.id) else {
            return failure(
                op,
                ResultStatus::Error,
                "unknown_operation",
                &op.id,
                format!("`{}` 未在 Worker adapter 中登记", op.id),
                "检查 worker operation_index",
            );
        };
        if let Some(reason) = &spec.missing {
            return failure(
                op,
                ResultStatus::NeedsComponent,
                "needs_backend",
                "worker",
                reason.clone(),
                "提供可用的 Python Worker 运行时或所需依赖",
            );
        }
        let mut call_inputs = inputs.clone();
        for (key, value) in &spec.fixed_request {
            call_inputs.insert(
                key.clone(),
                TypedValue {
                    schema: "application/json".into(),
                    value: value.clone(),
                },
            );
        }
        let call = WorkerCall {
            op: spec.worker_op.clone(),
            inputs: call_inputs,
            output_schema: spec.output_schema.clone(),
        };
        match (self.executor)(&call) {
            Ok(mut output) => {
                if output.schema.trim().is_empty() {
                    output.schema = spec.output_schema.clone();
                }
                if output.schema != op.output.schema {
                    return failure(
                        op,
                        ResultStatus::Error,
                        "schema_mismatch",
                        "output",
                        format!(
                            "Worker `{}` 返回 {}，期望 {}",
                            spec.worker_op, output.schema, op.output.schema
                        ),
                        "确认 Worker 返回与 operation_ports 一致的类型",
                    );
                }
                OperationResult {
                    schema: crate::SCHEMA_OPERATION_RESULT.into(),
                    operation: op.id.clone(),
                    status: ResultStatus::Ready,
                    output: Some(output),
                    issues: Vec::new(),
                    provenance: json!({
                        "component": op.component,
                        "version": op.version,
                        "bridge": "worker_catalog_adapter",
                        "worker_op": spec.worker_op,
                    }),
                }
            }
            Err(reason) => failure(
                op,
                ResultStatus::Error,
                "worker_failed",
                "worker",
                reason,
                "检查输入参数或 Worker 日志",
            ),
        }
    }
}
