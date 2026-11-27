//! One operation executor per component, discovered by the assembly catalog.

use crate::{AssemblyIssue, Operation, OperationResult, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Component implementation, independent of the calling interface.
pub trait ComponentAdapter: Send + Sync {
    /// Static component metadata.
    fn component(&self) -> crate::Component;
    /// Pure operation execution over already loaded typed inputs.
    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult;

    /// Coordinators can consume the same immutable catalog as their caller, including
    /// approved user definitions. Leaf adapters need no catalog and keep `invoke`.
    fn invoke_in(&self, _catalog: &crate::Catalog, operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        self.invoke(operation, inputs)
    }

    /// Operations with persisted inputs or outputs use the caller's existing store.
    fn invoke_with_store(
        &self,
        catalog: &crate::Catalog,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
        _store: Option<&atlas_store::Store>,
    ) -> OperationResult {
        self.invoke_in(catalog, operation, inputs)
    }
}

/// Common successful result constructor.
pub fn ready(
    operation: &Operation,
    value: Value,
    inputs: &BTreeMap<String, TypedValue>,
) -> OperationResult {
    OperationResult {
        schema: crate::SCHEMA_OPERATION_RESULT.into(),
        operation: operation.id.clone(),
        status: ResultStatus::Ready,
        output: Some(TypedValue {
            schema: operation.output.schema.clone(),
            value,
        }),
        issues: Vec::new(),
        provenance: provenance(operation, inputs),
    }
}

/// A missing/invalid result, with an explicit unlock condition.
pub fn failure(
    operation: &Operation,
    status: ResultStatus,
    code: &str,
    path: &str,
    message: impl Into<String>,
    unlock: &str,
) -> OperationResult {
    OperationResult {
        schema: crate::SCHEMA_OPERATION_RESULT.into(),
        operation: operation.id.clone(),
        status,
        output: None,
        issues: vec![AssemblyIssue {
            code: code.into(),
            path: path.into(),
            message: message.into(),
            unlock: unlock.into(),
        }],
        provenance: json!({"component": operation.component, "version": operation.version}),
    }
}

/// Deserialize an input without losing its path and unlock condition.
pub fn parse<T: serde::de::DeserializeOwned>(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
    name: &str,
) -> Result<T, OperationResult> {
    let value = inputs.get(name).ok_or_else(|| {
        failure(
            operation,
            ResultStatus::NeedsInput,
            "needs_input",
            name,
            format!("missing `{name}`"),
            "bind the declared typed input",
        )
    })?;
    serde_json::from_value(value.value.clone()).map_err(|error| {
        failure(
            operation,
            ResultStatus::Error,
            "invalid_input",
            name,
            error.to_string(),
            "supply evidence matching the port schema",
        )
    })
}

/// Serialize an operation output; a failure keeps the operation id and contract.
#[cfg(any(
    feature = "core_components",
    feature = "ledger_components",
    feature = "prescribe_components"
))]
pub fn serialize<T: serde::Serialize>(value: T) -> Result<Value, OperationResult> {
    serde_json::to_value(value).map_err(|error| OperationResult {
        schema: crate::SCHEMA_OPERATION_RESULT.into(),
        operation: "serialize".into(),
        status: ResultStatus::Error,
        output: None,
        issues: vec![crate::AssemblyIssue {
            code: "serialization".into(),
            path: "output".into(),
            message: error.to_string(),
            unlock: "check the component's serializable output contract".into(),
        }],
        provenance: Value::Null,
    })
}

/// Common failed-operation result for family adapters.
#[cfg(any(
    feature = "core_components",
    feature = "ledger_components",
    feature = "prescribe_components"
))]
pub fn failed(operation: &Operation, message: impl Into<String>) -> OperationResult {
    failure(operation, ResultStatus::Error, "operation_failed", &operation.id, message, "check identity, units, measured dependencies, explicit thresholds and missing/backend requirements")
}

fn provenance(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> Value {
    let identities: BTreeMap<&str, String> = inputs
        .iter()
        .map(|(name, input)| (name.as_str(), crate::digest_typed(input)))
        .collect();
    json!({
        "component": operation.component,
        "operation_version": operation.version,
        "deterministic": operation.deterministic,
        "read_only": operation.read_only,
        "inputs": identities,
    })
}

/// Operation descriptor helper whose inputs may be optional.
///
/// `operation` 把所有输入标成必填；真实的生产者往往有一个「有就用、没有就按缺测处理」
/// 的输入（例如 verdict 的语料画像：没有它 n-gram 支撑只能 `needs_probe`，而不是整条边不存在）。
/// 把这种输入标成必填会逼调用方造一份空画像，那是缩小表达力。
pub fn operation_with_optional(
    component: &str,
    name: &str,
    required: &[(&str, &str, &str)],
    optional: &[(&str, &str, &str)],
    output: (&str, &str, &str),
    available: bool,
    missing: Option<&str>,
) -> Operation {
    let port = |(name, schema, description): &(&str, &str, &str), required: bool| crate::Port {
        name: (*name).into(),
        schema: (*schema).into(),
        description: (*description).into(),
        required,
    };
    Operation {
        id: format!("{component}.{name}"),
        component: component.into(),
        version: "1".into(),
        inputs: required
            .iter()
            .map(|entry| port(entry, true))
            .chain(optional.iter().map(|entry| port(entry, false)))
            .collect(),
        constraints: Vec::new(),
        output: crate::Port {
            name: output.0.into(),
            schema: output.1.into(),
            description: output.2.into(),
            required: true,
        },
        deterministic: true,
        read_only: true,
        availability: if available {
            crate::Availability::Ready
        } else {
            crate::Availability::Unavailable
        },
        missing: missing.map(Into::into),
    }
}

/// Minimal operation descriptor helper.
pub fn operation(
    component: &str,
    name: &str,
    inputs: &[(&str, &str, &str)],
    output: (&str, &str, &str),
    available: bool,
    missing: Option<&str>,
) -> Operation {
    Operation {
        id: format!("{component}.{name}"),
        component: component.into(),
        version: "1".into(),
        inputs: inputs
            .iter()
            .map(|(name, schema, description)| crate::Port {
                name: (*name).into(),
                schema: (*schema).into(),
                description: (*description).into(),
                required: true,
            })
            .collect(),
        constraints: Vec::new(),
        output: crate::Port {
            name: output.0.into(),
            schema: output.1.into(),
            description: output.2.into(),
            required: true,
        },
        deterministic: true,
        read_only: true,
        availability: if available {
            crate::Availability::Ready
        } else {
            crate::Availability::Unavailable
        },
        missing: missing.map(Into::into),
    }
}

/// Attach declared cross-port constraints to an operation descriptor.
pub fn with_constraints(
    mut operation: Operation,
    constraints: &[(&str, &[&str])],
) -> Operation {
    operation.constraints = constraints
        .iter()
        .map(|(kind, ports)| crate::PortConstraint {
            kind: (*kind).into(),
            ports: ports.iter().map(|port| (*port).into()).collect(),
        })
        .collect();
    operation
}
