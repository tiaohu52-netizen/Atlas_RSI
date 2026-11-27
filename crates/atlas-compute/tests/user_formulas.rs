//! A computation can carry its own formula definitions as reproducible input.

use atlas_compute::{evaluate, solve, Computation, ComputeStatus, Query, SolutionKind};
use serde_json::{json, Value};

fn computation(source: Value) -> Computation {
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "user-formula",
        "inputs": [{"id": "x", "role": "artifact", "unit": "count", "value": 4}],
        "nodes": [{
            "id": "scale", "op": "atlas.user_scale", "level": "l2",
            "args": [{"port": "x", "input": "x"}],
            "outputs": [{"name": "value", "identity": {"unit": "count", "estimator": "analytic"}}]
        }],
        "outputs": [{
            "id": "result", "node": "scale", "port": "value", "quantity": "scaled",
            "unit": "count", "estimator": "analytic"
        }],
        "meta": {"formula_sources": source}
    }))
    .unwrap()
            }

#[test]
fn computation_executes_its_own_typed_formula_without_a_rust_whitelist() {
    let calculation = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    assert!(
        calculation.violations().is_empty(),
        "{:?}",
        calculation.violations()
    );
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(12.0)));
    assert!(result.violations_against(&calculation).is_empty());
    let serialized = serde_json::to_value(&calculation).unwrap();
    assert_eq!(
        serialized["meta"]["formula_sources"][0],
        "formula user_scale<u>(x: u) -> u = x * 3"
    );
}

#[test]
fn a_zero_argument_formula_is_a_valid_node() {
    let mut calculation = computation(json!(["formula constant() -> scalar = 3"]));
    calculation.nodes[0].op = "atlas.constant".into();
    calculation.nodes[0].args.clear();
    calculation.nodes[0].outputs[0].identity.unit = atlas_core::Unit::Scalar;
    calculation.outputs[0].unit = Some(atlas_core::Unit::Scalar);
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3.0)));
}

#[test]
fn fractional_unit_is_preserved_in_the_computation_result() {
    let mut calculation = computation(json!(["formula user_root<u>(x: u) -> sqrt(u) = sqrt(x)"]));
    calculation.nodes[0].op = "atlas.user_root".into();
    calculation.inputs[0].value = Some(json!(9));
    calculation.nodes[0].outputs[0].identity.unit = atlas_core::Unit::from_name("count^(1/2)");
    calculation.outputs[0].unit = Some(atlas_core::Unit::from_name("count^(1/2)"));
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3.0)));
    assert_eq!(result.outputs[0].unit.as_ref().unwrap().as_str(), "count^(1/2)");
    assert!(result.violations_against(&calculation).is_empty());
}

#[test]
fn invalid_formula_input_is_rejected_instead_of_silently_ignored() {
    for source in [
        json!("not-an-array"),
        json!(["formula broken("]),
        json!([42]),
    ] {
        let calculation = computation(source);
        let violations = calculation.contract_violations();
        assert!(
            violations.iter().any(|v| v.contains("formula_sources")),
            "{violations:?}"
        );
        assert!(evaluate(&calculation).is_err());
    }
}

#[test]
fn formula_output_unit_conflict_is_detected_before_execution() {
    let mut calculation = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    calculation.nodes[0].outputs[0].identity.unit = atlas_core::Unit::Ratio;
    calculation.outputs[0].unit = Some(atlas_core::Unit::Ratio);
    let violations = calculation.violations();
    assert!(
        violations
            .iter()
            .any(|v| v.contains("unit") || v.contains("单位")),
        "{violations:?}"
    );
    assert!(evaluate(&calculation).is_err());
}

#[test]
fn formulas_cannot_shadow_existing_primitives_or_shipped_definitions() {
    for source in [
        "formula add(x: scalar) -> scalar = x",
        "formula slice_norm(x: scalar[]) -> scalar = 0",
    ] {
        let calculation = computation(json!([source]));
        let violations = calculation.contract_violations();
        assert!(
            violations.iter().any(|v| v.contains("formula_sources")),
            "{violations:?}"
        );
    }
}

#[test]
fn custom_formula_definitions_do_not_leak_between_computations() {
    let first = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    assert_eq!(evaluate(&first).unwrap().status, ComputeStatus::Ok);
    let mut other = computation(json!([]));
    other.nodes[0].level = atlas_compute::Level::L1;
    let result = evaluate(&other).unwrap();
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
}

#[test]
fn user_formula_is_used_by_discrete_and_continuous_query_paths() {
    let mut calculation = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    calculation.inputs.push(
        serde_json::from_value(json!({
            "id": "unused", "role": "artifact", "unit": "count", "value": 0
        }))
        .unwrap(),
    );
    let discrete: Query = serde_json::from_value(json!({
        "schema": "atlas.query/1", "id": "discrete", "computation": calculation,
        "bindings": [{"kind": "domain", "input": "x", "candidates": [
            {"unit": "count", "value": 3}, {"unit": "count", "value": 4}
        ]}], "limits": {"max_assignments": 8}
    }))
    .unwrap();
    let result = solve(&discrete).unwrap();
    assert_eq!(
        result.outputs[0].kind,
        SolutionKind::Set,
        "{:#?}",
        result.outputs
    );
    assert!(result.violations_against(&discrete).is_empty());

    let continuous: Query = serde_json::from_value(json!({
        "schema": "atlas.query/1", "id": "continuous", "computation": discrete.computation,
        "bindings": [{"kind": "interval", "input": "unused", "low": 0, "high": 1}],
        "limits": {"max_assignments": 8}
    }))
    .unwrap();
    let result = solve(&continuous).unwrap();
    assert_eq!(
        result.outputs[0].kind,
        SolutionKind::Point,
        "{:#?}",
        result.outputs
    );
    assert_eq!(result.outputs[0].value, Some(json!(12.0)));
    assert!(result.violations_against(&continuous).is_empty());

    let mut pinned = continuous.clone();
    pinned.bindings = vec![serde_json::from_value(json!({
        "kind": "interval", "input": "x", "low": 5, "high": 5
    }))
    .unwrap()];
    let result = solve(&pinned).unwrap();
    assert_eq!(
        result.outputs[0].kind,
        SolutionKind::Point,
        "{:#?}",
        result.outputs
    );
    assert_eq!(
        result.outputs[0].value,
        Some(json!(15.0)),
        "must use the bound value, not the input's original 4"
    );

    let mut interval = pinned.clone();
    interval.bindings = vec![serde_json::from_value(json!({
        "kind": "interval", "input": "x", "low": 1, "high": 5
    }))
    .unwrap()];
    let result = solve(&interval).unwrap();
    // x 只被限定在 [1,5]（没有钉住）⇒ 现在求解器能沿用户公式的 AST 做区间传播，
    // 给出的是**有依据的区间**而不是 Unknown：这是能力的增加（以前这条路径整条不通）。
    // 仍然要求：不给出点解、不假装实现了什么、理由里不出现"没有实现"式的搪塞。
    assert_eq!(
        result.outputs[0].kind,
        SolutionKind::Interval,
        "free 输入必须给出区间而不是点解或 Unknown：{:#?}",
        result.outputs
    );
    assert_eq!(result.outputs[0].value, None, "区间解不能同时报一个点的值");
    assert!(!result.outputs[0]
        .reason
        .as_deref()
        .unwrap_or_default()
        .contains("没有实现"));
}

#[test]
fn matrix_formula_preserves_shape_and_axis_reduction() {
    let mut rows = computation(json!(["formula user_scale<u>(x: u[,]) -> u[] = norm_rows(x)"]));
    rows.inputs[0].value = Some(json!([[3.0, 4.0], [5.0, 12.0]]));
    assert!(rows.violations().is_empty(), "{:?}", rows.violations());
    let result = evaluate(&rows).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!([5.0, 13.0])));

    let mut scaled = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    scaled.inputs[0].value = Some(json!([[1.0, 2.0], [3.0, 4.0]]));
    let result = evaluate(&scaled).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!([[3.0, 6.0], [9.0, 12.0]])));
}

#[test]
fn existing_high_rank_elementwise_formula_keeps_its_shape() {
    let mut calculation = computation(json!(["formula user_scale<u>(x: u) -> u = x * 3"]));
    calculation.inputs[0].value = Some(json!([[[1.0, 2.0]], [[3.0, 4.0]]]));
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!([[[3.0, 6.0]], [[9.0, 12.0]]])));
}

#[test]
fn high_rank_input_does_not_compare_equal_to_a_flat_vector() {
    let mut calculation = computation(json!(["formula user_scale<u>(x: u[], y: u[]) -> u[] = x + y"]));
    calculation.inputs[0].value = Some(json!([[[1.0, 2.0]], [[3.0, 4.0]]]));
    let mut second = calculation.inputs[0].clone();
    second.id = "y".into();
    second.value = Some(json!([1.0, 2.0, 3.0, 4.0]));
    calculation.inputs.push(second);
    calculation.nodes[0].args.push(serde_json::from_value(json!({"port": "y", "input": "y"})).unwrap());
    let result = evaluate(&calculation).unwrap();
    assert_ne!(result.status, ComputeStatus::Ok);
    assert!(result.outputs[0].reason.as_deref().unwrap_or("").contains("形状不同"));
}
