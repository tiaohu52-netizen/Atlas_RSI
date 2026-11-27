//! Per-unit trajectory adapter. It never averages units into a total score.

use std::collections::BTreeMap;

use atlas_process::{
    unit_trajectory, UnitTrajectoryRequest, SCHEMA_UNIT_TRAJECTORY_REQUEST,
};
use serde_json::Value;

use crate::adapters::adapter::{failure, parse};
use crate::{Operation, OperationResult, ResultStatus, TypedValue};

pub(crate) fn invoke(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<Value, OperationResult> {
    let request = parse::<UnitTrajectoryRequest>(operation, inputs, "request")?;
    if request.schema != SCHEMA_UNIT_TRAJECTORY_REQUEST {
        return Err(failure(
            operation,
            ResultStatus::Error,
            "schema_mismatch",
            "request.schema",
            format!(
                "expected {SCHEMA_UNIT_TRAJECTORY_REQUEST}, got {}",
                request.schema
            ),
            "use the declared request schema",
        ));
    }
    Ok(serde_json::to_value(unit_trajectory(&request))
        .expect("unit trajectory serializes"))
}
