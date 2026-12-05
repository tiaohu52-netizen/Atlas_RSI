//! Emit runtime certificates for the Atlas formal conformance harness.
//!
//! The certificates are the runtime's own output: the node values the native
//! structural DAG computed, the topological order it used, and the compute
//! results it returned. This program asserts nothing about those values: the
//! judge is the Lean kernel, which decides whether the emitted certificate
//! satisfies the mapped theorems. A wrong runtime therefore shows up as a
//! failed kernel decision, not as a passing self-check.

use atlas_open_compute::contract::{ComputeRequest, ComputeStatus};
use atlas_open_compute::{dag, invoke};
use serde_json::{json, Map, Value};

fn dag_request(id: &str, nodes: Value, outputs: Value) -> ComputeRequest {
    let mut inputs = Map::new();
    inputs.insert("nodes".to_string(), nodes);
    inputs.insert("outputs".to_string(), outputs);
    ComputeRequest {
        id: id.to_string(),
        capability: "dag.execute".to_string(),
        inputs,
        params: Map::new(),
        provenance: Map::new(),
    }
}

fn status_name(status: ComputeStatus) -> &'static str {
    match status {
        ComputeStatus::Ready => "ready",
        ComputeStatus::NeedsInput => "needs_input",
        ComputeStatus::NeedsBackend => "needs_backend",
        ComputeStatus::Undetermined => "undetermined",
        ComputeStatus::Error => "error",
    }
}

fn dag_case(id: &str, nodes: Value, outputs: Value) -> Value {
    let request = dag_request(id, nodes.clone(), outputs.clone());
    let result = dag::execute(&request);
    let mut node_values = Map::new();
    if let Some(Value::Array(receipts)) = result.provenance.get("receipts") {
        for receipt in receipts {
            let node = receipt
                .get("node")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let value = receipt.get("value").cloned().unwrap_or(Value::Null);
            node_values.insert(node, value);
        }
    }
    let order = result
        .provenance
        .get("topological_order")
        .cloned()
        .unwrap_or(Value::Array(vec![]));
    json!({
        "id": id,
        "nodes": nodes,
        "outputs": outputs,
        "status": status_name(result.status),
        "issue_kind": result.issues.first().map(|issue| issue.kind.clone()).unwrap_or_default(),
        "issue_message": result.issues.first().map(|issue| issue.message.clone()).unwrap_or_default(),
        "topological_order": order,
        "node_values": node_values,
        "result_value": result.value.clone().unwrap_or(Value::Null),
    })
}

fn result_case(id: &str, request: ComputeRequest) -> Value {
    let result = invoke(request);
    let mut provenance_keys: Vec<String> = result
        .provenance
        .keys()
        .map(|key| key.to_string())
        .collect();
    provenance_keys.sort();
    json!({
        "id": id,
        "request_id": result.request_id,
        "provider_id": result.provider_id,
        "capability": result.capability,
        "status": status_name(result.status),
        "has_value": result.value.is_some(),
        "evidence_level": result.evidence_level,
        "provenance_keys": provenance_keys,
        "issue_kind": result.issues.first().map(|issue| issue.kind.clone()).unwrap_or_default(),
    })
}

fn interval_request(id: &str, expression: Value, intervals: Value) -> ComputeRequest {
    let mut inputs = Map::new();
    inputs.insert("expression".to_string(), expression);
    inputs.insert("intervals".to_string(), intervals);
    ComputeRequest {
        id: id.to_string(),
        capability: "interval.evaluate".to_string(),
        inputs,
        params: Map::new(),
        provenance: Map::new(),
    }
}

fn main() {
    let dag_cases = vec![
        dag_case(
            "forward_free_div",
            json!([
                {"id": "a", "op": "const", "value": "3"},
                {"id": "b", "op": "const", "value": "2"},
                {"id": "c", "op": "div", "args": ["a", "b"]}
            ]),
            json!(["c"]),
        ),
        dag_case(
            "forward_free_mixed",
            json!([
                {"id": "a", "op": "const", "value": "4"},
                {"id": "b", "op": "const", "value": "5"},
                {"id": "c", "op": "mul", "args": ["a", "b"]},
                {"id": "d", "op": "sub", "args": ["c", "a"]},
                {"id": "e", "op": "add", "args": ["d", "b"]}
            ]),
            json!(["c", "e"]),
        ),
        dag_case(
            "forward_reference_reordered",
            json!([
                {"id": "a", "op": "add", "args": ["b", "c"]},
                {"id": "b", "op": "const", "value": "1"},
                {"id": "c", "op": "const", "value": "2"}
            ]),
            json!(["a"]),
        ),
        dag_case(
            "division_by_zero",
            json!([
                {"id": "a", "op": "const", "value": "3"},
                {"id": "b", "op": "const", "value": "0"},
                {"id": "c", "op": "div", "args": ["a", "b"]}
            ]),
            json!(["c"]),
        ),
        dag_case(
            "unknown_input",
            json!([
                {"id": "a", "op": "add", "args": ["x", "y"]}
            ]),
            json!(["a"]),
        ),
    ];

    let result_cases = vec![
        result_case(
            "dag_ready",
            dag_request(
                "req-dag-ready",
                json!([
                    {"id": "a", "op": "const", "value": "3"},
                    {"id": "b", "op": "const", "value": "2"},
                    {"id": "c", "op": "div", "args": ["a", "b"]}
                ]),
                json!(["c"]),
            ),
        ),
        result_case(
            "dag_error",
            dag_request(
                "req-dag-error",
                json!([
                    {"id": "a", "op": "const", "value": "3"},
                    {"id": "b", "op": "const", "value": "0"},
                    {"id": "c", "op": "div", "args": ["a", "b"]}
                ]),
                json!(["c"]),
            ),
        ),
        result_case(
            "interval_ready",
            interval_request(
                "req-interval-ready",
                json!({"add": [{"const": "1/2"}, {"const": "1/3"}]}),
                json!({}),
            ),
        ),
        result_case(
            "interval_error",
            interval_request(
                "req-interval-error",
                json!({"add": [{"const": "1/2"}, {"const": "1/3"}]}),
                json!({"x": ["1", "0"]}),
            ),
        ),
    ];

    let payload = json!({
        "schema": "atlas.formal_runtime_certificate/1",
        "dag_cases": dag_cases,
        "result_cases": result_cases,
    });
    let text = serde_json::to_string_pretty(&payload).expect("serialize certificate");
    match std::env::args().nth(1) {
        Some(path) => {
            std::fs::write(path, text + "
").expect("write certificate file");
        }
        None => println!("{}", text),
    }
}
