use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

/// 等比谱 σ_i = 2·0.5^i（手算对照用）。
fn geometric(p: usize) -> Vec<f64> {
    (0..p).map(|i| 2.0 * 0.5f64.powi(i as i32)).collect()
}

fn request_body() -> Value {
    json!({
        "spectrum": geometric(8),
        "norm": "frobenius",
        "rank_budget": 3,
        "target_precision": 0.5,
        "perturbation_bound": 0.2,
        "cluster_index": 2
    })
}

#[test]
fn bound_is_catalog_callable_and_matches_closed_form() {
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_lowrank::SCHEMA_LOWRANK_BOUND_REQUEST, request_body()),
    )]);
    let result = Catalog::discover().invoke("lowrank.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_lowrank::SCHEMA_LOWRANK_BOUND);
    assert_eq!(output.value["spectrum_len"], 8);
    assert_eq!(output.value["norm"], "frobenius");
    // E_F(2)=0.577 > 0.5，E_F(3)=0.289 ≤ 0.5 ⇒ r_min=3
    assert_eq!(output.value["required_rank"], 3);
    // E_F(3)² = 4·0.25³·(1−0.25⁵)/(1−0.25) = 0.25·(1−0.0009765625)/0.75
    let expect_sq = 4.0 * 0.5f64.powi(6) * (1.0 - 0.5f64.powi(10)) / (1.0 - 0.25);
    assert!((output.value["tail_error"].as_f64().unwrap() - expect_sq.sqrt()).abs() < 1e-12);
    // gap_A = σ_2 − σ_3 = 0.5 − 0.25 = 0.25，η=0.2 ⇒ 0.2/0.05 = 4
    assert!((output.value["subspace_bound"].as_f64().unwrap() - 4.0).abs() < 1e-12);
}

#[test]
fn wide_rank_interval_is_undetermined_but_keeps_interval() {
    let body = json!({
        "spectrum": [5.0, 4.0, 3.0, 2.0, 1.0],
        "norm": "spectral",
        "rank_budget": 1,
        "perturbation_bound": 0.6,
        "rank_threshold": 2.5
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_lowrank::SCHEMA_LOWRANK_BOUND_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("lowrank.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert_eq!(output.value["rank_interval"], json!([2, 4]));
}

#[test]
fn non_descending_spectrum_is_needs_input() {
    let body = json!({
        "spectrum": [1.0, 3.0, 2.0],
        "norm": "spectral",
        "rank_budget": 1
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_lowrank::SCHEMA_LOWRANK_BOUND_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("lowrank.bound", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn unknown_lowrank_operation_is_error() {
    let result = Catalog::discover().invoke("lowrank.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
