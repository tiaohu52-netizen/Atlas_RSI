//! Admission of single-input scientific callbacks on a guarded catalog snapshot.
use crate::Fault;
use atlas_assembly::{
    AssemblyIssue, Catalog, InputValue, Invocation, OperationResult, ResultStatus,
    SCHEMA_OPERATION_RESULT,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

fn stamp() -> &'static str {
    atlas_core::worker_protocol_format("pure_contracts")
}

pub(super) struct PureContracts(BTreeSet<(String, String)>);

impl PureContracts {
    pub(super) fn parse(spec: &str) -> Result<Self, Fault> {
        let mut pairs = BTreeSet::new();
        for entry in spec.split(',') {
            let Some((input, output)) = entry.split_once('=') else {
                return Err(Fault::Usage(
                    "pure contracts require input_schema=output_schema".into(),
                ));
            };
            let (input, output) = (input.trim(), output.trim());
            if input.is_empty()
                || output.is_empty()
                || output.contains('=')
                || !pairs.insert((input.to_owned(), output.to_owned()))
            {
                return Err(Fault::Usage(
                    "empty, malformed or repeated pure contract".into(),
                ));
            }
        }
        Ok(Self(pairs))
    }

    pub(super) fn evaluate(
        &self,
        catalog: &Catalog,
        request: &Invocation,
        run: impl FnOnce() -> OperationResult,
    ) -> OperationResult {
        let Some(op) = catalog.operation(&request.operation) else {
            return denied(
                &request.operation,
                "unknown_operation",
                "operation is absent from the guarded catalog",
            );
        };
        let [port] = op.inputs.as_slice() else {
            return denied(
                &op.id,
                "pure_contract_mismatch",
                "callback must have exactly one request port",
            );
        };
        if port.name != "request"
            || !port.required
            || !self
                .0
                .contains(&(port.schema.clone(), op.output.schema.clone()))
        {
            return denied(
                &op.id,
                "pure_contract_mismatch",
                "callback ports do not match an admitted input/output contract",
            );
        }
        if request.inputs.len() != 1
            || request.inputs.get("request").map(|v| v.declared_schema())
                != Some(port.schema.as_str())
        {
            return denied(
                &op.id,
                "pure_contract_input",
                "supply the single typed request required by the admitted operation",
            );
        }
        // The dispatcher checks actual transitive effects before any execution, and again
        // for operations invoked dynamically by a coordinator.
        let mut result = run();
        if result.operation != op.id
            || (result.status == ResultStatus::Ready
                && result.output.as_ref().map(|v| v.schema.as_str())
                    != Some(op.output.schema.as_str()))
        {
            return denied(
                &op.id,
                "pure_contract_output",
                "actual operation or returned type disagrees with its declaration",
            );
        }
        if !result.provenance.is_object() {
            result.provenance = json!({"implementation":std::mem::take(&mut result.provenance)});
        }
        result.provenance["invocation_guard"] = Value::from(stamp());
        result.provenance["callback_operation"] = Value::from(op.id.clone());
        if let Some(InputValue::Inline { value }) = request.inputs.get("request") {
            result.provenance["callback_input_digest"] =
                Value::from(atlas_assembly::digest_typed(value));
        }
        if let Some(output) = &result.output {
            result.provenance["callback_output_digest"] =
                Value::from(atlas_assembly::digest_typed(output));
        }
        result
    }
}

fn denied(id: &str, code: &str, message: &str) -> OperationResult {
    OperationResult {
        schema: SCHEMA_OPERATION_RESULT.into(),
        operation: id.into(),
        status: ResultStatus::Error,
        output: None,
        issues: vec![AssemblyIssue {
            code: code.into(),
            path: id.into(),
            message: message.into(),
            unlock: "supply a matching read-only deterministic provider and request".into(),
        }],
        provenance: json!({"invocation_guard":stamp()}),
    }
}

#[cfg(test)]
mod tests;
