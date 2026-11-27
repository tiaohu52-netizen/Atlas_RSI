//! Function-candidate operation adapter. It only parses typed input and calls
//! the pure `atlas-process` implementation.

use std::collections::BTreeMap;

use atlas_process::{
    function_candidates, FunctionCandidatesRequest, SCHEMA_FUNCTION_CANDIDATES_REQUEST,
};
use serde_json::Value;

use crate::adapters::adapter::{failure, parse};
use crate::{Operation, OperationResult, ResultStatus, TypedValue};

pub(crate) fn invoke(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<Value, OperationResult> {
    let request = parse::<FunctionCandidatesRequest>(operation, inputs, "request")?;
    if request.schema != SCHEMA_FUNCTION_CANDIDATES_REQUEST {
        return Err(failure(
            operation,
            ResultStatus::Error,
            "schema_mismatch",
            "request.schema",
            format!(
                "expected {SCHEMA_FUNCTION_CANDIDATES_REQUEST}, got {}",
                request.schema
            ),
            "use the declared request schema",
        ));
    }
    Ok(serde_json::to_value(function_candidates(&request))
        .expect("function candidates serialize"))
}
