use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn spectrum_body() -> Value {
    json!({
        "schema": "atlas.curvature_spectrum/1",
        "lambdas": [0.5, 1.0, 2.0],
        "recurrence_form": "heavy_ball",
        "eta": 0.4,
        "beta": 0.25,
        "linearization_valid": true
    })
}

#[test]
fn stability_is_catalog_callable_and_matches_closed_form() {
    let inputs = BTreeMap::from([(
        "spectrum".into(),
        direct(atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM, spectrum_body()),
    )]);
    let result = Catalog::discover().invoke("optimizer.stability", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_optimizer::SCHEMA_UPDATE_STABILITY);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["stable"], true);
    assert_eq!(output.value["critical"], false);
    // s = 0.2, 0.4, 0.8 ∈ (0, 2.5) ⇒ 稳定
    assert!(output.value["margin"].as_f64().unwrap() > 0.0);
}

#[test]
fn critical_boundary_is_marginal_not_stable() {
    let body = json!({
        "schema": "atlas.curvature_spectrum/1",
        "lambdas": [0.5, 1.0, 2.0],
        "recurrence_form": "heavy_ball",
        "eta": 1.25,
        "beta": 0.25,
        "linearization_valid": true
    });
    let inputs = BTreeMap::from([(
        "spectrum".into(),
        direct(atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM, body),
    )]);
    let result = Catalog::discover().invoke("optimizer.stability", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    // ηλ_max = 2.5 = 2(1+β) ⇒ 临界
    assert_eq!(output.value["status"], "marginal");
    assert_eq!(output.value["critical"], true);
}

#[test]
fn rate_matches_gd_closed_form() {
    let body = json!({
        "schema": "atlas.curvature_spectrum/1",
        "lambdas": [0.5, 1.0, 2.0],
        "recurrence_form": "gd",
        "eta": 0.5,
        "beta": 0.0,
        "linearization_valid": true
    });
    let inputs = BTreeMap::from([(
        "spectrum".into(),
        direct(atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM, body),
    )]);
    let result = Catalog::discover().invoke("optimizer.rate", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_optimizer::SCHEMA_CONVERGENCE_RATE);
    assert_eq!(output.value["rate"], 0.75);
}

#[test]
fn singular_hessian_is_undetermined() {
    let body = json!({
        "schema": "atlas.curvature_spectrum/1",
        "bounds": {"mu": 0.0, "l": 2.0},
        "recurrence_form": "gd",
        "eta": 0.5,
        "beta": 0.0,
        "linearization_valid": true
    });
    let inputs = BTreeMap::from([(
        "spectrum".into(),
        direct(atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM, body),
    )]);
    let result = Catalog::discover().invoke("optimizer.rate", &inputs);
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}

#[test]
fn precondition_is_catalog_callable() {
    let body = json!({
        "schema": "atlas.curvature_spectrum/1",
        "lambdas": [0.5, 1.0, 2.0],
        "recurrence_form": "adam_diag",
        "eta": 0.001,
        "adam": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
        "linearization_valid": true
    });
    let inputs = BTreeMap::from([(
        "spectrum".into(),
        direct(atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM, body),
    )]);
    let result = Catalog::discover().invoke("optimizer.precondition", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_optimizer::SCHEMA_ADAM_PRECONDITION);
    assert_eq!(output.value["gain_curve"].as_array().unwrap().len(), 3);
    assert!(output.value["kappa_eff"].as_f64().unwrap() >= 1.0);
}

#[test]
fn unknown_optimizer_operation_is_error() {
    let result = Catalog::discover().invoke("optimizer.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
