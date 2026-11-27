//! Obligation-ledger query adapters. Queries are pure; model execution never
//! enters this component.

use std::collections::BTreeMap;

use atlas_process::{
    obligation_dependency_graph, obligation_gaps, obligation_status, ObligationLedger,
    SCHEMA_OBLIGATION_LEDGER,
};
use serde_json::Value;

use crate::adapters::adapter::{failure, parse};
use crate::{Operation, OperationResult, ResultStatus, TypedValue};

fn ledger(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<ObligationLedger, OperationResult> {
    let ledger = parse::<ObligationLedger>(operation, inputs, "ledger")?;
    if ledger.schema != SCHEMA_OBLIGATION_LEDGER {
        return Err(failure(
            operation,
            ResultStatus::Error,
            "schema_mismatch",
            "ledger.schema",
            format!(
                "expected {SCHEMA_OBLIGATION_LEDGER}, got {}",
                ledger.schema
            ),
            "use the declared ledger schema",
        ));
    }
    Ok(ledger)
}

pub(crate) fn status(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<Value, OperationResult> {
    let ledger = ledger(operation, inputs)?;
    let subject = parse::<String>(operation, inputs, "subject_id")?;
    Ok(serde_json::to_value(obligation_status(&ledger, &subject))
        .expect("obligation status report serializes"))
}

pub(crate) fn gaps(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<Value, OperationResult> {
    let ledger = ledger(operation, inputs)?;
    Ok(serde_json::to_value(obligation_gaps(&ledger))
        .expect("obligation gaps report serializes"))
}

pub(crate) fn dependency_graph(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<Value, OperationResult> {
    let ledger = ledger(operation, inputs)?;
    Ok(serde_json::to_value(obligation_dependency_graph(&ledger))
        .expect("obligation dependency graph serializes"))
}
