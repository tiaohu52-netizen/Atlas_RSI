use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn reference_body(gamma: f64, sigma2: f64) -> Value {
    json!({
        "schema": atlas_spectral::SCHEMA_SPECTRAL_REFERENCE,
        "family": "marchenko_pastur",
        "gamma": gamma,
        "sigma2": sigma2,
        "support_a": sigma2 * (1.0 - gamma.sqrt()).powi(2),
        "support_b": sigma2 * (1.0 + gamma.sqrt()).powi(2),
        "atom_at_zero": if gamma > 1.0 { 1.0 - 1.0 / gamma } else { 0.0 },
        "moment0": 1.0,
        "moment1": sigma2,
        "moment2": sigma2 * sigma2 * (1.0 + gamma),
        "status": "ready",
        "provenance": {"estimator": "analytic_null_model"}
    })
}

#[test]
fn reference_is_catalog_callable_and_preserves_status() {
    let request = json!({"gamma": 0.5, "sigma2": 1.0});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(
            atlas_spectral::SCHEMA_SPECTRAL_REFERENCE_REQUEST,
            request,
        ),
    )]);
    let result = Catalog::discover().invoke("spectral.reference", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_spectral::SCHEMA_SPECTRAL_REFERENCE);
    assert_eq!(output.value["family"], "marchenko_pastur");
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["provenance"]["estimator"], "analytic_null_model");
    // 闭式对照：gamma=0.5, sigma2=1 ⇒ b = (1+sqrt(0.5))^2
    let expect_b = (1.0 + 0.5f64.sqrt()).powi(2);
    assert!((output.value["support_b"].as_f64().unwrap() - expect_b).abs() < 1e-12);
    assert!((output.value["moment2"].as_f64().unwrap() - 1.5).abs() < 1e-12);
}

#[test]
fn reference_missing_gamma_is_needs_input() {
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(
            atlas_spectral::SCHEMA_SPECTRAL_REFERENCE_REQUEST,
            json!({"sigma2": 1.0}),
        ),
    )]);
    let result = Catalog::discover().invoke("spectral.reference", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn reference_heavy_tail_is_undetermined() {
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(
            atlas_spectral::SCHEMA_SPECTRAL_REFERENCE_REQUEST,
            json!({"gamma": 0.5, "sigma2": 1.0, "moment_decl": {"variance_finite": false}}),
        ),
    )]);
    let result = Catalog::discover().invoke("spectral.reference", &inputs);
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}

#[test]
fn deviation_without_calibration_is_undetermined() {
    let request = json!({
        "reference": reference_body(0.5, 1.0),
        "observation": [0.2, 0.5, 1.0, 2.5],
        "statistic": "ks"
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_spectral::SCHEMA_SPECTRAL_DEVIATION_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("spectral.deviation", &inputs);
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}

#[test]
fn deviation_with_calibration_is_ready() {
    let request = json!({
        "reference": reference_body(0.5, 1.0),
        "observation": [0.2, 0.5, 1.0, 2.5],
        "statistic": "ks",
        "null_calibration": {"null_ks": [0.05, 0.06, 0.07]},
        "alpha": 0.05
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_spectral::SCHEMA_SPECTRAL_DEVIATION_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("spectral.deviation", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_spectral::SCHEMA_SPECTRAL_DEVIATION);
    assert_eq!(output.value["statistic"], "spectral_ks");
}

#[test]
fn unknown_spectral_operation_is_error() {
    let inputs = BTreeMap::new();
    let result = Catalog::discover().invoke("spectral.nope", &inputs);
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}

#[test]
fn spectral_component_declares_non_authorities() {
    let manifest = Catalog::discover().manifest();
    let components = manifest["components"].as_array().unwrap();
    let component = components
        .iter()
        .find(|c| c["id"] == "spectral")
        .expect("spectral 组件必须注册");
    let non_authorities: Vec<&str> = component["non_authorities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert!(non_authorities.contains(&"loading tensor payloads"));
    assert!(non_authorities.contains(&"forward execution"));
}
