//! Process evidence operations. External execution remains outside this adapter.

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_process::{
    compare_benchmark, compare_histories, compare_persistent_change, compose_units, evaluate_unit,
    select_regions, transport_unit, BenchmarkArm, ProcessBatch, RegionMeasure, UnitCompositionRequest,
    UnitEvaluateRequest, UnitTransportRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Parallel process component; owns no CLI or external model runtime.
pub struct ProcessAdapter;

impl ComponentAdapter for ProcessAdapter {
    fn component(&self) -> Component {
        Component {
            id: "process".into(),
            version: "1".into(),
            operations: vec![
                operation("process", "validate", &[("batch", atlas_process::SCHEMA_PROCESS_BATCH, "externally recorded process batch")], ("report", "atlas.process_validation/1", "self-consistency report"), true, None),
                operation("process", "compare_fork", &[
                    ("baseline", atlas_process::SCHEMA_PROCESS_BATCH, "baseline run"),
                    ("counterfactual", atlas_process::SCHEMA_PROCESS_BATCH, "externally executed fork"),
                    ("fork_event", atlas_assembly_contract::SCHEMA_VALUE_STRING, "shared event id"),
                ], ("comparison", "atlas.process_fork_comparison/1", "matched process response"), true, None),
                operation("process", "compare_persistent", &[
                    ("before", atlas_process::SCHEMA_PROCESS_BATCH, "fresh probes before realization change"),
                    ("after", atlas_process::SCHEMA_PROCESS_BATCH, "fresh probes after realization change"),
                    ("fresh_event_ids", atlas_assembly_contract::SCHEMA_VALUE_STRING_ARRAY, "explicit fresh probe ids"),
                ], ("comparison", "atlas.process_persistent_comparison/1", "fresh-context realization response"), true, None),
                operation("process", "benchmark", &[
                    ("baseline", "atlas.process_benchmark_arm/1", "baseline answer-log-probability arm"),
                    ("arm", "atlas.process_benchmark_arm/1", "paired intervention arm"),
                ], ("comparison", "atlas.process_benchmark_comparison/1", "paired macro/micro/margin/NLL contrast"), true, None),
                operation("process", "select_regions", &[
                    ("measures", "atlas.process_region_measures/1", "calibration gradient regions"),
                    ("fraction", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "fraction in (0,1]"),
                    ("descending", atlas_assembly_contract::SCHEMA_VALUE_BOOL, "true=high gradient; false=matched low-gradient control"),
                ], ("regions", "atlas.process_region_selection/1", "ordered region subset"), true, None),
                operation("process", "unit_evaluate", &[("request", atlas_process::SCHEMA_UNIT_EVALUATE_REQUEST, "unit declaration, observation functional and measured signals")], ("result", atlas_process::SCHEMA_UNIT_RESULT, "unit response with full identity, region and missing signals"), true, None),
                operation("process", "unit_transport", &[("request", atlas_process::SCHEMA_UNIT_TRANSPORT_REQUEST, "two unit results and a declared transport")], ("transport", atlas_process::SCHEMA_UNIT_TRANSPORT, "comparable / incomparable / undetermined with evidence references"), true, None),
                operation("process", "unit_composition", &[("request", atlas_process::SCHEMA_UNIT_COMPOSITION_REQUEST, "two unit results and a composition declaration")], ("composition", atlas_process::SCHEMA_UNIT_COMPOSITION, "additive composition with explicit residual accounting"), true, None),
                operation("process", "unit_trajectory", &[("request", atlas_process::SCHEMA_UNIT_TRAJECTORY_REQUEST, "per-unit observations over checkpoints or time")], ("trajectory", atlas_process::SCHEMA_UNIT_TRAJECTORY, "per-unit series with gaps; never a total score"), true, None),
                operation("process", "function_candidates", &[("request", atlas_process::SCHEMA_FUNCTION_CANDIDATES_REQUEST, "unit results, intervention records and an explicit grouping rule")], ("candidates", atlas_process::SCHEMA_FUNCTION_CANDIDATES_RESULT, "response-profile candidates plus unexplained observations"), true, None),
                operation("process", "obligation_status", &[("ledger", atlas_process::SCHEMA_OBLIGATION_LEDGER, "obligation ledger"), ("subject_id", atlas_assembly_contract::SCHEMA_VALUE_STRING, "obligation to report")], ("report", atlas_process::SCHEMA_OBLIGATION_REPORT, "declared and effective status with unlock condition"), true, None),
                operation("process", "obligation_gaps", &[("ledger", atlas_process::SCHEMA_OBLIGATION_LEDGER, "obligation ledger")], ("report", atlas_process::SCHEMA_OBLIGATION_REPORT, "unresolved items and unavailable authorities"), true, None),
                operation("process", "obligation_dependency_graph", &[("ledger", atlas_process::SCHEMA_OBLIGATION_LEDGER, "obligation ledger")], ("report", atlas_process::SCHEMA_OBLIGATION_REPORT, "nodes, edges, roots and cycles"), true, None),
            ],
            non_authorities: vec!["model execution", "training", "intervention", "automatic agent loops"].into_iter().map(Into::into).collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "process.validate" => parse::<ProcessBatch>(operation, inputs, "batch").map(|batch| json!(batch.validate())),
            "process.compare_fork" => (|| {
                let baseline = parse::<ProcessBatch>(operation, inputs, "baseline")?;
                let counterfactual = parse::<ProcessBatch>(operation, inputs, "counterfactual")?;
                let fork = parse::<String>(operation, inputs, "fork_event")?;
                Ok(serde_json::to_value(compare_histories(&baseline, &counterfactual, &fork)).expect("comparison serializes"))
            })(),
            "process.compare_persistent" => (|| {
                let before = parse::<ProcessBatch>(operation, inputs, "before")?;
                let after = parse::<ProcessBatch>(operation, inputs, "after")?;
                let ids = parse::<Vec<String>>(operation, inputs, "fresh_event_ids")?;
                let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
                Ok(serde_json::to_value(compare_persistent_change(&before, &after, &ids)).expect("comparison serializes"))
            })(),
            "process.benchmark" => (|| {
                let baseline = parse::<BenchmarkArm>(operation, inputs, "baseline")?;
                let arm = parse::<BenchmarkArm>(operation, inputs, "arm")?;
                compare_benchmark(&baseline, &arm).and_then(|value| serde_json::to_value(value).map_err(|error| error.to_string())).map_err(|message| {
                    crate::adapters::adapter::failure(operation, ResultStatus::Error, "incomparable", "baseline/arm", message, "align item ids, answers, choice shapes and finite units")
                })
            })(),
            "process.select_regions" => (|| {
                let measures = parse::<Vec<RegionMeasure>>(operation, inputs, "measures")?;
                let fraction = parse::<f64>(operation, inputs, "fraction")?;
                let descending = parse::<bool>(operation, inputs, "descending")?;
                select_regions(&measures, fraction, descending).and_then(|value| serde_json::to_value(value).map_err(|error| error.to_string())).map_err(|message| {
                    crate::adapters::adapter::failure(operation, ResultStatus::Error, "invalid_selection", "measures/fraction", message, "supply finite measures and a fraction in (0,1]")
                })
            })(),
            "process.unit_evaluate" => (|| {
                let request = parse::<UnitEvaluateRequest>(operation, inputs, "request")?;
                Ok(serde_json::to_value(evaluate_unit(&request)).expect("unit result serializes"))
            })(),
            "process.unit_transport" => (|| {
                let request = parse::<UnitTransportRequest>(operation, inputs, "request")?;
                Ok(serde_json::to_value(transport_unit(&request)).expect("unit transport serializes"))
            })(),
            "process.unit_composition" => (|| {
                let request = parse::<UnitCompositionRequest>(operation, inputs, "request")?;
                Ok(serde_json::to_value(compose_units(&request)).expect("unit composition serializes"))
            })(),
            "process.unit_trajectory" => crate::execution::process_trajectory::invoke(operation, inputs),
            "process.function_candidates" => crate::execution::process_function::invoke(operation, inputs),
            "process.obligation_status" => crate::execution::process_obligation::status(operation, inputs),
            "process.obligation_gaps" => crate::execution::process_obligation::gaps(operation, inputs),
            "process.obligation_dependency_graph" => crate::execution::process_obligation::dependency_graph(operation, inputs),
            _ => return crate::adapters::adapter::failure(operation, ResultStatus::Error, "unknown_operation", &operation.id, "operation is not implemented by this component", "use the current catalog"),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(result) => result,
        }
    }
}