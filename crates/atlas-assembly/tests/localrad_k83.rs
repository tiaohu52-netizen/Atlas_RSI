//! K83 接入集成测试：`learning.{local_rademacher,fast_rate,complexity_profile}`
//! 走 Catalog → adapter → atlas-localrad。
//!
//! 断言的是 K83 §7 的实测对照值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不训练。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn invoke(operation: &str, name: &str, schema: &str, value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        operation,
        &BTreeMap::from([(name.into(), direct(schema, value))]),
    )
}

#[test]
fn exact_enumeration_matches_hand_value() {
    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({
            "method": "exact_enum",
            "n": 2,
            "c": 1.0,
            "values": [[1.0, 1.0], [1.0, -1.0]]
        }),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_localrad::SCHEMA_LOCAL_RADEMACHER);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert!((output.value["rademacher_value"].as_f64().unwrap() - 1.0).abs() < 1e-15);
    assert_eq!(output.value["local_set_size"], 2);
    assert_eq!(output.value["vacuous"], false, "R=1.0 不是空泛读数");
}

#[test]
fn local_massart_two_sided_form_holds() {
    // K83 §7：N=2, n=2 的精确值 1.0 被 K8 的 `ln N` 形式违反，两尾形式成立。
    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({
            "method": "local_massart",
            "n": 2,
            "c": 1.0,
            "pf2": [0.0, 0.0],
            "r": 0.5
        }),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    let bound = output.value["rademacher_value"].as_f64().unwrap();
    assert!((bound - (2.0f64 * (2.0 * 2.0f64).ln() / 2.0).sqrt()).abs() < 1e-15, "{bound}");
    assert!(bound >= 1.0, "两尾界必须盖住精确值 1.0");
}

#[test]
fn dudley_and_khintchine_match_hand_values() {
    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({
            "method": "dudley_entropy",
            "n": 100, "c": 1.0, "c_d": 12.0, "b": 1.0, "x_max": 1.0, "d": 10
        }),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!(
        (output.value["rademacher_value"].as_f64().unwrap() - 5.372336156279).abs() < 1e-9,
        "{}",
        output.value["rademacher_value"]
    );

    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({"method": "khintchine", "n": 100, "c": 1.0, "b": 1.0, "x_max": 1.0}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert!((output.value["rademacher_value"].as_f64().unwrap() - 0.1).abs() < 1e-15);
}

#[test]
fn fast_rate_and_bernstein_predicate() {
    let result = invoke(
        "learning.fast_rate",
        "request",
        atlas_localrad::SCHEMA_FAST_RATE_REQUEST,
        json!({
            "n": 1000, "delta": 0.05, "beta": 1.0, "k": 1.0, "c_beta": 1.0,
            "pf": 0.5, "pf2": 0.25
        }),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_localrad::SCHEMA_FAST_RATE_BOUND);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    let bound = output.value["bound_value"].as_f64().unwrap();
    assert!((bound - 20.0f64.ln() / 1000.0).abs() < 1e-12, "{bound}");
    assert_eq!(output.value["exponent"], 1.0);
    assert_eq!(output.value["bernstein_holds"], true);
}

#[test]
fn complexity_profile_grades_are_data() {
    for (term, grade) in [
        ("exact_local_rademacher", "computable_from_KA0_KA1"),
        ("empirical_local_rademacher", "needs_backend"),
        ("excess_risk", "needs_backend"),
        ("coverage_function", "undetermined"),
    ] {
        let result = invoke(
            "learning.complexity_profile",
            "request",
            "atlas.value.string/1",
            json!({"term": term}),
        );
        assert_eq!(result.status, ResultStatus::Ready, "{term}: {result:#?}");
        let output = result.output.unwrap();
        assert_eq!(output.schema, atlas_localrad::SCHEMA_COMPLEXITY_PROFILE);
        assert_eq!(output.value["grade"], grade, "{term}");
    }
    // 未登记 term ⇒ NeedsInput。
    let result = invoke(
        "learning.complexity_profile",
        "request",
        "atlas.value.string/1",
        json!({"term": "not_a_term"}),
    );
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "learning_input_missing");
}

#[test]
fn missing_and_undetermined_paths_are_honest() {
    // 缺 values ⇒ NeedsInput。
    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({"method": "exact_enum", "n": 2}),
    );
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "learning_input_missing");

    // n > 16 ⇒ Undetermined。
    let result = invoke(
        "learning.local_rademacher",
        "request",
        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
        json!({"method": "exact_enum", "n": 17, "values": [vec![0.0; 17]]}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "learning_undetermined");
    assert!(result.issues[0].message.contains("enumeration_size_exceeded"));

    // β 越界 ⇒ Undetermined。
    let result = invoke(
        "learning.fast_rate",
        "request",
        atlas_localrad::SCHEMA_FAST_RATE_REQUEST,
        json!({"n": 100, "delta": 0.05, "beta": 0.0, "k": 1.0, "c_beta": 1.0}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
