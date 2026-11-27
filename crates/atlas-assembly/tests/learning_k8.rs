use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

#[test]
fn vc_bound_is_catalog_callable_and_matches_closed_form() {
    let request = json!({"family": "vc", "n": 1000, "d_vc": 50, "delta": 0.05});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_learning::SCHEMA_GENERALIZATION_BOUND);
    assert_eq!(output.value["family"], "vc");
    let expect = ((8.0f64 / 1000.0)
        * (50.0 * ((2.0f64 * 1000.0 / 50.0).ln() + 1.0) + (4.0f64 / 0.05).ln()))
    .sqrt();
    assert!((output.value["bound_value"].as_f64().unwrap() - expect).abs() < 1e-12);
    assert_eq!(
        output.value["provenance"]["estimator"],
        "generalization_bound"
    );
}

#[test]
fn nfl_is_exact_identity() {
    let request = json!({"family": "nfl"});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["bound_value"], 0.5);
}

#[test]
fn d_vc_above_2n_is_undetermined() {
    let request = json!({"family": "vc", "n": 10, "d_vc": 21, "delta": 0.05});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.bound", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert!(output.value["reason"]
        .as_str()
        .unwrap()
        .contains("vc_dimension_exceeds_2n"));
}

#[test]
fn missing_family_parameter_is_needs_input() {
    let request = json!({"family": "vc", "delta": 0.05});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.bound", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn grade_is_catalog_callable() {
    let request = json!({"term": "empirical_rademacher"});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_COMPUTABILITY_GRADE_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.grade", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_learning::SCHEMA_COMPUTABILITY_GRADE);
    assert_eq!(output.value["grade"], "needs_backend");
    assert_eq!(output.value["required_level"], "L1");
}

#[test]
fn gap_ready_and_violated() {
    let request = json!({"bound_value": 0.5, "measured_gap": 0.3, "vacuous": false});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_GAP_REQUEST, request),
    )]);
    let result = Catalog::discover().invoke("learning.gap", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_learning::SCHEMA_BOUND_GAP);
    assert_eq!(output.value["gap"], 0.2);

    let violated = json!({"bound_value": 0.2, "measured_gap": 0.3, "vacuous": false});
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_learning::SCHEMA_BOUND_GAP_REQUEST, violated),
    )]);
    let result = Catalog::discover().invoke("learning.gap", &inputs);
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}

#[test]
fn unknown_learning_operation_is_error() {
    let result = Catalog::discover().invoke("learning.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
