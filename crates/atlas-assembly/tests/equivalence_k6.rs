//! K6 接入集成测试：`equivalence.{divergence,coverage}` 走 Catalog → adapter → crate。
//!
//! 断言的是**闭式手算值**与三态语义（ready / undetermined / needs_input），
//! 不复用被测内核。两条实现路径的执行仍是 `needs_backend`，本测试不执行任何路径。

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
        "schema": "atlas.implementation_equivalence/1",
        "definition": "argmin ||Ax-b||_2",
        "path_a": {"algorithm": "householder", "forms_gram": false, "orthogonalization": "householder"},
        "path_b": {"algorithm": "normal_equations", "forms_gram": true, "orthogonalization": "cholesky"},
        "input_set": [
            {"a": [[2.0, 0.0], [0.0, 2.0]], "b": [2.0, 4.0],
             "xp": [1.0, 0.0], "xq": [1.0, 1.0], "xstar": [1.0, 2.0]}
        ],
        "reference_kind": "second_implementation",
        "tau_eta": 1e-6,
        "tau_fd": 1e-6,
        "eps_eq": 1e-3
    })
}

fn divergence_inputs() -> BTreeMap<String, TypedValue> {
    BTreeMap::from([(
        "declaration".into(),
        direct(
            atlas_equivalence::SCHEMA_IMPLEMENTATION_EQUIVALENCE,
            declaration_body(),
        ),
    )])
}

#[test]
fn divergence_matches_hand_computed_closed_form() {
    let result = Catalog::discover().invoke("equivalence.divergence", &divergence_inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_equivalence::SCHEMA_DIVERGENCE_MEASUREMENT);
    // ‖(1,0)−(1,1)‖ = 1；fd = 2/(1+√2) = 2(√2−1)
    let fd = output.value["fd_sequence"][0].as_f64().unwrap();
    assert!((fd - 2.0 * (2.0f64.sqrt() - 1.0)).abs() < 1e-12, "{fd}");
    // fe_a = ‖(1,0)−(1,2)‖/‖(1,2)‖ = 2/√5
    let fe_a = output.value["fe_sequence_a"][0].as_f64().unwrap();
    assert!((fe_a - 2.0 / 5.0f64.sqrt()).abs() < 1e-12, "{fe_a}");
    // fe_b = ‖(1,1)−(1,2)‖/‖(1,2)‖ = 1/√5
    let fe_b = output.value["fe_sequence_b"][0].as_f64().unwrap();
    assert!((fe_b - 1.0 / 5.0f64.sqrt()).abs() < 1e-12, "{fe_b}");
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["equivalence_verdict"], "non_equivalent");
}

#[test]
fn missing_margin_downgrades_to_undetermined_but_keeps_readings() {
    let mut body = declaration_body();
    body["eps_eq"] = Value::Null;
    let result = Catalog::discover().invoke(
        "equivalence.divergence",
        &BTreeMap::from([(
            "declaration".into(),
            direct(atlas_equivalence::SCHEMA_IMPLEMENTATION_EQUIVALENCE, body),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Ready, "读数仍应产出：{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["equivalence_verdict"], "undetermined");
    assert!(output.value["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r.as_str().unwrap().contains("missing_equivalence_margin")));
    assert_eq!(output.value["fd_sequence"].as_array().unwrap().len(), 1);
}

#[test]
fn absent_reference_is_undetermined() {
    let mut body = declaration_body();
    body["reference_kind"] = json!("absent");
    let result = Catalog::discover().invoke(
        "equivalence.divergence",
        &BTreeMap::from([(
            "declaration".into(),
            direct(atlas_equivalence::SCHEMA_IMPLEMENTATION_EQUIVALENCE, body),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert!(output.value["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r.as_str().unwrap().contains("reference_missing")));
}

#[test]
fn empty_input_set_is_needs_input() {
    let mut body = declaration_body();
    body["input_set"] = json!([]);
    let result = Catalog::discover().invoke(
        "equivalence.divergence",
        &BTreeMap::from([(
            "declaration".into(),
            direct(atlas_equivalence::SCHEMA_IMPLEMENTATION_EQUIVALENCE, body),
        )]),
    );
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "equivalence_input_missing");
}

#[test]
fn coverage_ratio_matches_hand_computed_closed_form() {
    let result = Catalog::discover().invoke(
        "equivalence.coverage",
        &BTreeMap::from([(
            "request".into(),
            direct(
                atlas_equivalence::SCHEMA_COVERAGE_REQUEST,
                json!({
                    "regions": ["r1", "r2", "r3", "r4", "r5"],
                    "relations": ["additivity"],
                    "covered": 2,
                    "missing_region_pairs": 2,
                    "relation_deviations": [1e-12],
                    "tol": 1e-8
                }),
            ),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_equivalence::SCHEMA_METAMORPHIC_COVERAGE);
    assert_eq!(output.value["covered"], 2);
    assert_eq!(output.value["missing_region_pairs"], 2);
    assert_eq!(output.value["total"], 5);
    let ratio = output.value["coverage_ratio"].as_f64().unwrap();
    assert!((ratio - 2.0 / 3.0).abs() < 1e-12, "{ratio}");
    assert_eq!(output.value["status"], "ready");
}

#[test]
fn zero_total_coverage_is_undetermined() {
    let result = Catalog::discover().invoke(
        "equivalence.coverage",
        &BTreeMap::from([(
            "request".into(),
            direct(
                atlas_equivalence::SCHEMA_COVERAGE_REQUEST,
                json!({
                    "regions": ["r1", "r2"],
                    "relations": ["additivity"],
                    "covered": 0,
                    "missing_region_pairs": 2,
                    "relation_deviations": [],
                    "tol": 1e-8
                }),
            ),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "equivalence_undetermined");
    assert!(result.issues[0].message.contains("zero_denominator"));
}
