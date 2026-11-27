//! K32 接入集成测试：`lowrank.sparse_recovery` 走 Catalog → adapter → atlas-csrec。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 ℓ1 最小化。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "lowrank.sparse_recovery",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_csrec::SCHEMA_CSREC_REQUEST, value),
        )]),
    )
}

#[test]
fn coherence_and_uniqueness_bound() {
    let result = invoke(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "k": 1, "delta_2k": 0.3
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_csrec::SCHEMA_CSREC);
    assert_eq!(output.value["status"], "ready");
    assert!((output.value["mutual_coherence"].as_f64().unwrap() - 0.6).abs() < 1e-15);
    assert!((output.value["l0_uniqueness_bound"].as_f64().unwrap() - 4.0 / 3.0).abs() < 1e-15);
    assert_eq!(output.value["l0_recoverable"], true);
    assert_eq!(output.value["rip_l1_sufficient"], true);
    assert_eq!(output.value["rip_source"], "declared");
    assert!((output.value["rip_l1_threshold"].as_f64().unwrap() - 0.4142135623730951).abs() < 1e-15);
}

#[test]
fn combinatorial_rip_and_dt_are_honestly_undetermined() {
    let result = invoke(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "compute_rip": true
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("rip_combinatorial"));

    let result = invoke(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "request_dt": true
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output
        .value["reason"]
        .as_str()
        .unwrap()
        .contains("dt_phase_transition_not_registered"));
}

#[test]
fn degenerate_matrix_paths() {
    let result = invoke(json!({"matrix": [[1.0, 0.0], [0.0, 1.0]], "k": 1}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "ready");
    assert!(output.value["l0_uniqueness_bound"].is_null());

    let result = invoke(json!({"matrix": [[1.0]]}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("too_few_columns")));

    let result = invoke(json!({"matrix": [[0.0, 0.0], [1.0, 0.0]]}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("zero_column")));
}
