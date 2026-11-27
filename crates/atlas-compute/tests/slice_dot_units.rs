//! The formula's unit must survive the computation graph and its result.

use atlas_compute::{evaluate, Computation, ComputeStatus, NodePort};
use atlas_core::Unit;
use serde_json::json;

fn dot_computation(left: &str, right: &str, output: &str) -> Computation {
    let port = NodePort::new("value", Unit::from_name(output));
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "dot-units",
        "inputs": [
            { "id": "x", "role": "artifact", "unit": left, "value": [1.0, 2.0] },
            { "id": "y", "role": "artifact", "unit": right, "value": [3.0, 4.0] }
        ],
        "nodes": [{
            "id": "dot",
            "op": "atlas.slice_dot",
            "level": "l2",
            "args": [{ "port": "x", "input": "x" }, { "port": "y", "input": "y" }],
            "outputs": [port]
        }],
        "outputs": [{
            "id": "result",
            "node": "dot",
            "port": "value",
            "quantity": "example.dot",
            "unit": output,
            "estimator": "analytic"
        }]
    }))
    .unwrap()
            }

fn assert_dot_result(left: &str, right: &str, output: &str) {
    let computation = dot_computation(left, right, output);
    let result = evaluate(&computation).expect("well-formed dot computation");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(11.0)));
    assert_eq!(result.outputs[0].unit, Some(Unit::from_name(output)));
    assert!(result.violations_against(&computation).is_empty());
}

#[test]
fn dot_computation_produces_a_squared_count_unit() {
    assert_dot_result("count", "count", "count^2");
}

#[test]
fn dot_computation_produces_a_mixed_unit_product() {
    assert_dot_result("count", "seconds", "count*seconds");
}

#[test]
fn dot_accepts_an_algebraically_equivalent_declared_output_unit() {
    assert_dot_result("count", "seconds", "seconds*count");
}

#[test]
fn dimensionless_dot_computation_keeps_existing_behavior() {
    assert_dot_result("scalar", "scalar", "scalar");
}

#[test]
fn dot_computation_never_labels_a_squared_unit_as_scalar() {
    let computation = dot_computation("count", "count", "scalar");
    assert!(!computation.violations().is_empty());
    assert!(evaluate(&computation).is_err());
}

#[test]
fn dot_does_not_treat_two_scalars_as_one_element_vectors() {
    let mut computation = dot_computation("scalar", "scalar", "scalar");
    computation.inputs[0].value = Some(json!(2.0));
    computation.inputs[1].value = Some(json!(3.0));
    assert!(!computation.violations().is_empty());
    assert!(evaluate(&computation).is_err());
}

#[test]
fn scalar_formula_lifts_singleton_arrays_without_collapsing_them() {
    // 标量公式对数组按元素提升：单元素数组是**长度为 1 的数组**，结果仍是数组，
    // 不会被悄悄折叠成一个标量。
    let mut computation = dot_computation("count", "count", "share");
    computation.nodes[0].op = "atlas.slice_affordance".into();
    // 端口名必须命名它喂的形参（`graph.arg_ports`）：这条 op 的签名是 (available, needed)。
    computation.nodes[0].args[0].port = "available".into();
    computation.nodes[0].args[1].port = "needed".into();
    computation.inputs[0].value = Some(json!([10.0]));
    computation.inputs[1].value = Some(json!([5.0]));
    assert!(computation.violations().is_empty(), "{:?}", computation.violations());
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.outputs[0].value, Some(json!([0.5])));
}

fn dot_with_declared_vectors() -> Computation {
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "mixed-vectors",
        "nodes": [
            {
                "id": "x", "op": "atlas.const", "level": "l2",
                "params": {"value": [1.0, 2.0]},
                "outputs": [{"name": "value", "identity": {
                    "unit": "count", "scope": "train", "estimator": "measured", "frame": "shared"
                }}]
            },
            {
                "id": "y", "op": "atlas.const", "level": "l2",
                "params": {"value": [3.0, 4.0]},
                "outputs": [{"name": "value", "identity": {
                    "unit": "seconds", "scope": "train", "estimator": "measured", "frame": "shared"
                }}]
            },
            {
                "id": "dot", "op": "atlas.slice_dot", "level": "l2",
                "args": [{"port": "x", "node": "x"}, {"port": "y", "node": "y"}],
                "outputs": [{"name": "value", "identity": {"unit": "count*seconds", "estimator": "analytic"}}]
            }
        ],
        "outputs": [{
            "id": "result", "node": "dot", "port": "value", "quantity": "example.dot",
            "unit": "count*seconds", "estimator": "analytic"
        }]
    })).unwrap()
            }

#[test]
fn dot_of_declared_vectors_can_combine_different_units_in_the_same_frame() {
    let computation = dot_with_declared_vectors();
    let result = evaluate(&computation).expect("different units can be multiplied");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(11.0)));
    assert!(result.violations_against(&computation).is_empty());
}

#[test]
fn dot_of_vectors_from_different_declared_frames_is_rejected() {
    let mut computation = dot_with_declared_vectors();
    computation.nodes[1].outputs[0].identity.frame = Some("other".into());
    let violations = computation.violations();
    assert!(
        violations.iter().any(|v| v.contains("frame")),
        "{violations:?}"
    );
}
