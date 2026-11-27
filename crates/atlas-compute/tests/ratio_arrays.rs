//! 公式化后的 `atlas.ratio` / `atlas.share` 必须保持原来的形状能力：
//! 标量、数组逐元素、标量广播，以及逐元素零分母报错。

use atlas_compute::{evaluate, Computation, ComputeStatus};
use serde_json::{json, Value};

fn computation(op: &str, unit: &str, left: Value, right: Value) -> Computation {
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "ratio",
        "inputs": [
            {"id": "a", "role": "artifact", "unit": "count", "value": left},
            {"id": "b", "role": "artifact", "unit": "count", "value": right}
        ],
        "nodes": [{
            "id": "q", "op": op, "level": "l2",
            "args": [{"port": "x", "input": "a"}, {"port": "y", "input": "b"}],
            "outputs": [{"name": "v", "identity": {"unit": unit, "estimator": "atlas.ratio"}}]
        }],
        "outputs": [{
            "id": "o", "node": "q", "port": "v", "quantity": "share", "unit": unit
        }]
    }))
    .unwrap()
            }

fn value_of(computation: &Computation) -> Value {
    let result = evaluate(computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    result.outputs[0].value.clone().unwrap()
}

#[test]
fn ratio_and_share_keep_array_support() {
    let ratio = computation(
        "atlas.ratio",
        "ratio",
        json!([3.0, 4.0]),
        json!([6.0, 8.0]),
    );
    assert_eq!(value_of(&ratio), json!([0.5, 0.5]));

    let share = computation(
        "atlas.share",
        "share",
        json!([3.0, 4.0]),
        json!([6.0, 8.0]),
    );
    assert_eq!(value_of(&share), json!([0.5, 0.5]));
}

#[test]
fn scalar_operands_still_work() {
    let ratio = computation("atlas.ratio", "ratio", json!(3.0), json!(6.0));
    assert_eq!(value_of(&ratio), json!(0.5));
}

#[test]
fn a_scalar_denominator_broadcasts_over_a_vector() {
    let ratio = computation("atlas.ratio", "ratio", json!([3.0, 4.0]), json!(2.0));
    assert_eq!(value_of(&ratio), json!([1.5, 2.0]));
}

#[test]
fn zero_denominator_is_an_error_per_element() {
    let ratio = computation("atlas.ratio", "ratio", json!([1.0, 2.0]), json!([1.0, 0.0]));
    let result = evaluate(&ratio).unwrap();
    assert_eq!(result.status, ComputeStatus::Error, "{:#?}", result.outputs);
    let reason = result.outputs[0].reason.as_deref().unwrap_or_default();
    assert!(reason.contains("分母"), "{reason}");
}

#[test]
fn mismatched_array_lengths_are_rejected() {
    let ratio = computation("atlas.ratio", "ratio", json!([1.0, 2.0]), json!([1.0]));
    let result = evaluate(&ratio).unwrap();
    assert_eq!(result.status, ComputeStatus::Error, "{:#?}", result.outputs);
}
