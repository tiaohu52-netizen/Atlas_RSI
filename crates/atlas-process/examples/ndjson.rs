//! Development NDJSON consumer for externally recorded process evidence.
//!
//! This is not a second CLI: it reads one JSON request per line and writes one
//! JSON reply per line. It never loads a model, never applies an intervention,
//! and never decides an action.
//!

use atlas_process::{
    compare_benchmark, compare_histories, compare_persistent_change, select_regions, BenchmarkArm,
    ProcessBatch, RegionMeasure,
};
use serde_json::{json, Value};
use std::io::{self, BufRead};

fn handle(line: &str) -> Value {
    let request: Value = match serde_json::from_str(line) {
        Ok(request) => request,
        Err(parse_error) => return error("invalid_json", parse_error),
    };
    match request.get("op").and_then(Value::as_str) {
        Some("schema") => serde_json::to_value(ProcessBatch::json_schema()).unwrap_or_else(|schema_error| error("schema", schema_error)),
        Some("validate") => match batch(&request, "batch") {
            Ok(batch) => json!({"ok": batch.validate().is_ok(), "report": batch.validate()}),
            Err(response) => response,
        },
        Some("compare_fork") => {
            let baseline = batch(&request, "baseline");
            let counterfactual = batch(&request, "counterfactual");
            let fork = request.get("fork_event").and_then(Value::as_str).unwrap_or("");
            match (baseline, counterfactual) {
                (Ok(baseline), Ok(counterfactual)) if !fork.is_empty() => json!({"comparison": compare_histories(&baseline, &counterfactual, fork)}),
                (Err(response), _) | (_, Err(response)) => response,
                _ => json!({"error": {"type": "usage", "message": "fork_event is required"}}),
            }
        }
        Some("compare_persistent") => {
            let before = batch(&request, "before");
            let after = batch(&request, "after");
            let ids: Vec<&str> = request.get("fresh_event_ids").and_then(Value::as_array).map(|items| items.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            match (before, after) {
                (Ok(before), Ok(after)) => json!({"comparison": compare_persistent_change(&before, &after, &ids)}),
                (Err(response), _) | (_, Err(response)) => response,
            }
        }
        Some("benchmark") => {
            let baseline = request.get("baseline").cloned().and_then(|value| serde_json::from_value::<BenchmarkArm>(value).ok());
            let arm = request.get("arm").cloned().and_then(|value| serde_json::from_value::<BenchmarkArm>(value).ok());
            match (baseline, arm) {
                (Some(baseline), Some(arm)) => match compare_benchmark(&baseline, &arm) {
                    Ok(comparison) => json!({"comparison": comparison}),
                    Err(message) => json!({"error": {"type": "benchmark", "message": message}}),
                },
                _ => json!({"error": {"type": "usage", "message": "valid baseline and arm are required"}}),
            }
        }
        Some("regions") => {
            let measures = request.get("measures").cloned().and_then(|value| serde_json::from_value::<Vec<RegionMeasure>>(value).ok());
            let fraction = request.get("fraction").and_then(Value::as_f64).unwrap_or(0.0);
            let descending = request.get("descending").and_then(Value::as_bool).unwrap_or(true);
            match measures {
                Some(measures) => match select_regions(&measures, fraction, descending) {
                    Ok(regions) => json!({"regions": regions}),
                    Err(message) => json!({"error": {"type": "regions", "message": message}}),
                },
                None => json!({"error": {"type": "usage", "message": "valid measures are required"}}),
            }
        }
        _ => json!({"error": {"type": "usage", "message": "op must be schema, validate, compare_fork, compare_persistent, benchmark, or regions"}}),
    }
}

fn batch(request: &Value, key: &str) -> Result<ProcessBatch, Value> {
    request
        .get(key)
        .cloned()
        .ok_or_else(|| json!({"error": {"type": "usage", "message": format!("`{key}` is required")}}))
        .and_then(|value| serde_json::from_value::<ProcessBatch>(value).map_err(|parse_error| error("contract", parse_error)))
}

fn error(kind: &str, err: impl std::fmt::Display) -> Value {
    json!({"error": {"type": kind, "message": err.to_string()}})
}

fn main() {
    for line in io::stdin().lock().lines() {
        match line {
            Ok(line) if line.trim().is_empty() => continue,
            Ok(line) => println!("{}", handle(&line)),
            Err(read_error) => {
                println!("{}", error("io", read_error));
                break;
            }
        }
    }
}
