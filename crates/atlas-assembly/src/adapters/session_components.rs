//! Session operations: open, append, report, revalidate and validate a view.

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{AssemblyIssue, Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_session::{
    append_entry, model_view_violations, open_session, report_session, revalidate_session,
    session_violations, ModelView, Session, SessionAppendRequest, SessionOpenRequest,
    SessionRevalidateRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Session component.
pub struct SessionComponents;

impl SessionComponents {
    fn invalid(
        operation: &Operation,
        errors: Vec<String>,
        path: &str,
    ) -> OperationResult {
        OperationResult {
            schema: crate::SCHEMA_OPERATION_RESULT.into(),
            operation: operation.id.clone(),
            status: ResultStatus::Error,
            output: None,
            issues: errors
                .into_iter()
                .map(|message| AssemblyIssue {
                    code: "session_invalid".into(),
                    path: path.into(),
                    message,
                    unlock: "fix the session entries; missing reasons stay explicit".into(),
                })
                .collect(),
            provenance: json!({"component": "session", "version": "1"}),
        }
    }
}

impl ComponentAdapter for SessionComponents {
    fn component(&self) -> Component {
        Component {
            id: "session".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "session",
                    "open",
                    &[(
                        "request",
                        atlas_session::SCHEMA_SESSION_OPEN_REQUEST,
                        "id, created_at, optional title, initial bindings",
                    )],
                    (
                        "session",
                        atlas_session::SCHEMA_SESSION,
                        "new explicit session manifest",
                    ),
                    true,
                    None,
                ),
                operation(
                    "session",
                    "append",
                    &[(
                        "request",
                        atlas_session::SCHEMA_SESSION_APPEND_REQUEST,
                        "session plus the next entry (seq must match)",
                    )],
                    (
                        "session",
                        atlas_session::SCHEMA_SESSION,
                        "session with the entry appended",
                    ),
                    true,
                    None,
                ),
                operation(
                    "session",
                    "report",
                    &[(
                        "session",
                        atlas_session::SCHEMA_SESSION,
                        "explicit session manifest",
                    )],
                    (
                        "report",
                        atlas_session::SCHEMA_SESSION_REPORT,
                        "entries, evidence refs, unresolved variables",
                    ),
                    true,
                    None,
                ),
                operation(
                    "session",
                    "revalidate",
                    &[(
                        "request",
                        atlas_session::SCHEMA_SESSION_REVALIDATE_REQUEST,
                        "session, changed binding and replacement model",
                    )],
                    (
                        "revalidation",
                        atlas_session::SCHEMA_SESSION_REVALIDATION,
                        "affected entries and conservative revalidation status",
                    ),
                    true,
                    None,
                ),
                operation(
                    "session",
                    "validate_view",
                    &[(
                        "view",
                        atlas_session::SCHEMA_MODEL_VIEW,
                        "declared model view",
                    )],
                    (
                        "view",
                        atlas_session::SCHEMA_MODEL_VIEW,
                        "validated model view",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "natural-language question parsing".into(),
                "hidden conversation memory".into(),
                "evidence revalidation".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "session.open" => {
                let request = match parse::<SessionOpenRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                if request.schema != atlas_session::SCHEMA_SESSION_OPEN_REQUEST {
                    return failure(
                        operation,
                        ResultStatus::Error,
                        "schema_mismatch",
                        "request.schema",
                        format!(
                            "expected {}, got {}",
                            atlas_session::SCHEMA_SESSION_OPEN_REQUEST,
                            request.schema
                        ),
                        "use the declared request schema",
                    );
                }
                let session = open_session(
                    request.id,
                    request.created_at,
                    request.title,
                    request.bindings,
                );
                let errors = session_violations(&session);
                if !errors.is_empty() {
                    return Self::invalid(operation, errors, "request");
                }
                ready(operation, json!(session), inputs)
            }
            "session.append" => {
                let request =
                    match parse::<SessionAppendRequest>(operation, inputs, "request") {
                        Ok(request) => request,
                        Err(result) => return result,
                    };
                if request.schema != atlas_session::SCHEMA_SESSION_APPEND_REQUEST {
                    return failure(
                        operation,
                        ResultStatus::Error,
                        "schema_mismatch",
                        "request.schema",
                        format!(
                            "expected {}, got {}",
                            atlas_session::SCHEMA_SESSION_APPEND_REQUEST,
                            request.schema
                        ),
                        "use the declared request schema",
                    );
                }
                let mut session: Session = request.session;
                if let Err(errors) = append_entry(&mut session, request.entry) {
                    return Self::invalid(operation, errors, "request.entry");
                }
                ready(operation, json!(session), inputs)
            }
            "session.report" => {
                let session = match parse::<Session>(operation, inputs, "session") {
                    Ok(session) => session,
                    Err(result) => return result,
                };
                let errors = session_violations(&session);
                if !errors.is_empty() {
                    return Self::invalid(operation, errors, "session");
                }
                ready(operation, json!(report_session(&session)), inputs)
            }
            "session.revalidate" => {
                let request =
                    match parse::<SessionRevalidateRequest>(operation, inputs, "request") {
                        Ok(request) => request,
                        Err(result) => return result,
                    };
                if request.schema != atlas_session::SCHEMA_SESSION_REVALIDATE_REQUEST {
                    return failure(
                        operation,
                        ResultStatus::Error,
                        "schema_mismatch",
                        "request.schema",
                        format!(
                            "expected {}, got {}",
                            atlas_session::SCHEMA_SESSION_REVALIDATE_REQUEST,
                            request.schema
                        ),
                        "use the declared request schema",
                    );
                }
                match revalidate_session(&request.session, &request.binding, request.to) {
                    Ok(revalidation) => ready(operation, json!(revalidation), inputs),
                    Err(errors) => Self::invalid(operation, errors, "request"),
                }
            }
            "session.validate_view" => {
                let view = match parse::<ModelView>(operation, inputs, "view") {
                    Ok(view) => view,
                    Err(result) => return result,
                };
                let errors = model_view_violations(&view);
                if !errors.is_empty() {
                    return Self::invalid(operation, errors, "view");
                }
                ready(operation, json!(view), inputs)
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
