//! Evidence-envelope operations: answerable scope, update validity, executable
//! witness and method sensitivity.
//!
//! Every operation is a declaration-level check on evidence the caller already
//! measured. The component executes no model, invents no threshold, and never
//! promotes "no witness found" into identifiability.

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_envelope::{
    assess_answerability, assess_sensitivity, assess_validity, search_witness, AnswerableRequest,
    RevalidationRequest, SensitivityRequest, WitnessRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Evidence-envelope component.
pub struct EnvelopeComponents;

impl EnvelopeComponents {
    /// The request's own `schema` must equal the port it arrived on; otherwise two
    /// contract versions would silently decide which fields are required.
    fn expect_schema(
        operation: &Operation,
        supplied: &str,
        declared: &str,
        path: &str,
    ) -> Result<(), OperationResult> {
        if supplied == declared {
            return Ok(());
        }
        Err(failure(
            operation,
            ResultStatus::Error,
            "schema_mismatch",
            path,
            format!("expected {declared}, got {supplied}"),
            "use the declared request schema",
        ))
    }

    /// A rejected declaration: the reason is the component's own message, and no
    /// partial assessment is emitted.
    fn invalid(operation: &Operation, problem: String, path: &str) -> OperationResult {
        failure(
            operation,
            ResultStatus::Error,
            "envelope_declaration_invalid",
            path,
            problem,
            "declare the missing identity, status or bound; the envelope does not infer them",
        )
    }
}

impl ComponentAdapter for EnvelopeComponents {
    fn component(&self) -> Component {
        Component {
            id: "envelope".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "envelope",
                    "assess",
                    &[(
                        "request",
                        atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST,
                        "declared requirements, predicate and evidence summary",
                    )],
                    (
                        "assessment",
                        atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT,
                        "answerable / insufficient / undetermined / invalid with matched evidence",
                    ),
                    true,
                    None,
                ),
                operation(
                    "envelope",
                    "revalidate",
                    &[(
                        "request",
                        atlas_envelope::schema::SCHEMA_REVALIDATION_REQUEST,
                        "conclusion record, model change and declared bound",
                    )],
                    (
                        "update",
                        atlas_envelope::schema::SCHEMA_UPDATE_ASSESSMENT,
                        "unaffected / bounded / must_remeasure / undetermined",
                    ),
                    true,
                    None,
                ),
                operation(
                    "envelope",
                    "witness",
                    &[(
                        "request",
                        atlas_envelope::schema::SCHEMA_WITNESS_REQUEST,
                        "candidate class, observations, target question and tolerances",
                    )],
                    (
                        "witness",
                        atlas_envelope::schema::SCHEMA_EXECUTABLE_WITNESS,
                        "verified / no_witness / invalid plus the disagreeing pair",
                    ),
                    true,
                    None,
                ),
                operation(
                    "envelope",
                    "sensitivity",
                    &[(
                        "request",
                        atlas_envelope::schema::SCHEMA_SENSITIVITY_REQUEST,
                        "protocol dimensions, variants, controls and declared conclusion labels",
                    )],
                    (
                        "sensitivity",
                        atlas_envelope::schema::SCHEMA_METHOD_SENSITIVITY,
                        "sensitive / stable / undetermined / untested with flips and gaps",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "measurement".into(),
                "statistical sufficiency proof".into(),
                "inventing thresholds or numeric bounds".into(),
                "turning no_witness into identifiability".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "envelope.assess" => {
                let request = match parse::<AnswerableRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                if let Err(result) = Self::expect_schema(
                    operation,
                    &request.schema,
                    atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST,
                    "request.schema",
                ) {
                    return result;
                }
                match assess_answerability(&request) {
                    Ok(assessment) => ready(operation, json!(assessment), inputs),
                    Err(problem) => Self::invalid(operation, problem, "request"),
                }
            }
            "envelope.revalidate" => {
                let request = match parse::<RevalidationRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                if let Err(result) = Self::expect_schema(
                    operation,
                    &request.schema,
                    atlas_envelope::schema::SCHEMA_REVALIDATION_REQUEST,
                    "request.schema",
                ) {
                    return result;
                }
                match assess_validity(&request) {
                    Ok(assessment) => ready(operation, json!(assessment), inputs),
                    Err(problem) => Self::invalid(operation, problem, "request"),
                }
            }
            "envelope.witness" => {
                let request = match parse::<WitnessRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                if let Err(result) = Self::expect_schema(
                    operation,
                    &request.schema,
                    atlas_envelope::schema::SCHEMA_WITNESS_REQUEST,
                    "request.schema",
                ) {
                    return result;
                }
                match search_witness(&request) {
                    Ok(witness) => ready(operation, json!(witness), inputs),
                    Err(problem) => Self::invalid(operation, problem, "request"),
                }
            }
            "envelope.sensitivity" => {
                let request = match parse::<SensitivityRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                if let Err(result) = Self::expect_schema(
                    operation,
                    &request.schema,
                    atlas_envelope::schema::SCHEMA_SENSITIVITY_REQUEST,
                    "request.schema",
                ) {
                    return result;
                }
                match assess_sensitivity(&request) {
                    Ok(sensitivity) => ready(operation, json!(sensitivity), inputs),
                    Err(problem) => Self::invalid(operation, problem, "request"),
                }
            }
            _ => failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                &operation.id,
                "operation is not implemented by this component",
                "use the current catalog",
            ),
        }
    }
}
