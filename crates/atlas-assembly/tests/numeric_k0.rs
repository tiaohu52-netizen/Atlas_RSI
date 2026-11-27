use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn request_body() -> Value {
    json!({
        "scheme": {
            "schema": "atlas.numeric_scheme/1",
            "significand_bits": 24,
            "rounding": "nearest_even",
            "fma_contraction": "off",
            "overflow_observed": null,
            "underflow_ftz": null
        },
        "topology": {"n": 16, "kind": {"kind": "serial"}, "leaf_order_digest": null},
        "sum_abs": 100.0,
        "abs_sum": 80.0,
        "second_topology": {"n": 16, "kind": {"kind": "pairwise"}, "leaf_order_digest": null},
        "measured_abs_error": 0.5,
        "conditions": [
            {"id": "C1", "state": "holds"},
            {"id": "C2", "state": "holds"},
            {"id": "C3", "state": "holds"},
            {"id": "C4", "state": "holds"},
            {"id": "C5", "state": "holds"}
        ]
    })
}

#[test]
fn bound_is_catalog_callable_and_matches_closed_form() {
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_numeric::SCHEMA_NUMERIC_BOUND_REQUEST, request_body()),
    )]);
    let result = Catalog::discover().invoke("numeric.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_numeric::SCHEMA_NUMERIC_BOUND);
    // 串行 n=16 ⇒ k=15
    assert_eq!(output.value["topology"]["depth_k"], 15);
    assert_eq!(output.value["certificate"]["verdict"], "certified");
    assert_eq!(output.value["provenance"]["estimator"], "numeric_reduction");
    // γ_15 = 15u/(1-15u)，u = 2^-24；绝对界 = γ_15 * 100
    let u = 2.0f64.powi(-24);
    let gamma = (15.0 * u) / (1.0 - 15.0 * u);
    let expect = gamma * 100.0;
    assert!((output.value["abs_bound"].as_f64().unwrap() - expect).abs() < 1e-12);
    // κ = 100/80 = 1.25
    assert!((output.value["condition_number"].as_f64().unwrap() - 1.25).abs() < 1e-12);
    // BAD = (γ_15 + γ_4) * 1.25
    let gamma_b = (4.0 * u) / (1.0 - 4.0 * u);
    let expect_bad = (gamma + gamma_b) * 1.25;
    assert!((output.value["bad_bound"].as_f64().unwrap() - expect_bad).abs() < 1e-12);
    // 实测比值
    assert!((output.value["measured_ratio"].as_f64().unwrap() - 0.5 / expect).abs() < 1e-12);
}

#[test]
fn ku_out_of_domain_is_undetermined_but_keeps_depth() {
    let body = json!({
        "scheme": {
            "schema": "atlas.numeric_scheme/1",
            "significand_bits": 11,
            "rounding": "nearest_even",
            "fma_contraction": "off"
        },
        "topology": {"n": 4096, "kind": {"kind": "serial"}, "leaf_order_digest": null},
        "sum_abs": 131072.0,
        "conditions": []
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_numeric::SCHEMA_NUMERIC_BOUND_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("numeric.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert!(output.value["reason"].as_str().unwrap().contains("ku_ge_1"));
    // 深度记账保留
    assert_eq!(output.value["topology"]["depth_k"], 4095);
}

#[test]
fn missing_significand_bits_is_needs_input() {
    let body = json!({
        "scheme": {
            "schema": "atlas.numeric_scheme/1",
            "significand_bits": 0,
            "rounding": "nearest_even",
            "fma_contraction": "off"
        },
        "topology": {"n": 16, "kind": {"kind": "serial"}, "leaf_order_digest": null},
        "sum_abs": 100.0
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_numeric::SCHEMA_NUMERIC_BOUND_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("numeric.bound", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn empty_conditions_do_not_certify() {
    let mut body = request_body();
    body["conditions"] = json!([]);
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_numeric::SCHEMA_NUMERIC_BOUND_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("numeric.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["certificate"]["verdict"], "undetermined");
    assert!(output.value["certificate"]["reasons"][0]
        .as_str()
        .unwrap()
        .contains("no_conditions_declared"));
}

#[test]
fn unknown_numeric_operation_is_error() {
    let result = Catalog::discover().invoke("numeric.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
