use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn declaration_body() -> Value {
    json!({
        "schema": "atlas.norm_dynamics/1",
        "recentering": true,
        "rescale": true,
        "epsilon": 0.0,
        "gamma": 1.0,
        "n_layers": 4,
        "residual_scale": [0.5, 0.5, 0.5, 0.5],
        "increment_variance": [1.0, 1.0, 1.0, 1.0],
        "v0": 1.0,
        "assumptions": {"A1": "true", "A2": "true", "A3": "true", "A4": "true"},
        "v_max": 10.0
    })
}

#[test]
fn recurrence_is_catalog_callable_and_matches_closed_form() {
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_normdyn::SCHEMA_NORM_DYNAMICS, declaration_body()),
    )]);
    let result = Catalog::discover().invoke("normdyn.recurrence", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_normdyn::SCHEMA_RESIDUAL_RECURRENCE);
    assert_eq!(output.value["status"], "ready");
    // v_L = 1 + 4·0.25 = 2
    assert_eq!(output.value["final_variance"], 2.0);
    assert_eq!(output.value["variance_trajectory"], json!([1.0, 1.25, 1.5, 1.75, 2.0]));
    // 爆炸深度 = ceil((10 − 1)/0.25) = 36
    assert_eq!(output.value["explosion_depth"], 36);
    assert_eq!(
        output.value["provenance"]["estimator"],
        "norm_dynamics.variance_recurrence"
    );
}

#[test]
fn missing_recentering_is_needs_input() {
    let mut body = declaration_body();
    body["recentering"] = Value::Null;
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_normdyn::SCHEMA_NORM_DYNAMICS, body),
    )]);
    let result = Catalog::discover().invoke("normdyn.recurrence", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn unknown_assumption_is_undetermined() {
    let mut body = declaration_body();
    body["assumptions"] = json!({"A1": "true", "A2": "unknown", "A3": "true", "A4": "true"});
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_normdyn::SCHEMA_NORM_DYNAMICS, body),
    )]);
    let result = Catalog::discover().invoke("normdyn.recurrence", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert!(output.value["reasons"].as_array().unwrap()[0]
        .as_str()
        .unwrap()
        .contains("A2"));
}

#[test]
fn absent_v_max_leaves_explosion_depth_null() {
    let mut body = declaration_body();
    body["v_max"] = Value::Null;
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_normdyn::SCHEMA_NORM_DYNAMICS, body),
    )]);
    let result = Catalog::discover().invoke("normdyn.recurrence", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!(output.value["explosion_depth"].is_null());
}

#[test]
fn unknown_normdyn_operation_is_error() {
    let result = Catalog::discover().invoke("normdyn.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
