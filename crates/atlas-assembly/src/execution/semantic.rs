//! Semantic-candidate operations. Scores never authorize a consciousness claim.

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{AssemblyIssue, Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_semantic::{
    project_run, semantic_violations, Repair, SemanticEvaluationInput, SemanticProjectionSet,
    SemanticRun,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Parallel semantic projection component.
pub struct SemanticAdapter;

impl ComponentAdapter for SemanticAdapter {
    fn component(&self) -> Component {
        Component {
            id: "semantic".into(),
            version: "1".into(),
            operations: vec![operation(
                "semantic", "project",
                &[
                    ("run", atlas_semantic::SCHEMA_SEMANTIC_RUN, "observed candidate-score run"),
                    ("inputs", atlas_semantic::SCHEMA_SEMANTIC_EVALUATION_INPUTS, "per-observation quality evidence keyed by observation id"),
                ],
                ("projections", atlas_semantic::SCHEMA_SEMANTIC_PROJECTION_SET, "candidate-only semantic projections"),
                true, None,
            )],
            non_authorities: vec!["consciousness detection", "automatic causal promotion", "model execution", "hidden-state human translation without evidence"].into_iter().map(Into::into).collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        if operation.id != "semantic.project" {
            return crate::adapters::adapter::failure(operation, ResultStatus::Error, "unknown_operation", &operation.id, "operation is not implemented by this component", "use the current catalog");
        }
        let run = match parse::<SemanticRun>(operation, inputs, "run") {
            Ok(run) => run,
            Err(result) => return result,
        };
        let evaluation_inputs = match parse::<BTreeMap<String, SemanticEvaluationInput>>(operation, inputs, "inputs") {
            Ok(inputs) => inputs,
            Err(result) => return result,
        };
        let mut repairs = semantic_violations(&run);
        match project_run(&run, &evaluation_inputs) {
            Ok(projections) if repairs.is_empty() => ready(
                operation,
                json!(SemanticProjectionSet::new(run.run_id.clone(), projections)),
                inputs,
            ),
            Ok(_) => semantic_issues(operation, repairs, inputs),
            Err(mut found) => {
                repairs.append(&mut found);
                semantic_issues(operation, repairs, inputs)
            }
        }
    }
}

fn semantic_issues(operation: &Operation, repairs: Vec<Repair>, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    OperationResult {
        schema: crate::SCHEMA_OPERATION_RESULT.into(),
        operation: operation.id.clone(),
        status: ResultStatus::Error,
        output: None,
        issues: repairs.into_iter().map(|repair| AssemblyIssue {
            code: repair.code,
            path: repair.path,
            message: "semantic candidate input is not well-defined".into(),
            unlock: repair.unlock,
        }).collect(),
        provenance: json!({
            "component": operation.component,
            "candidate_only": true,
            "inputs": inputs.keys().collect::<Vec<_>>(),
        }),
    }
}