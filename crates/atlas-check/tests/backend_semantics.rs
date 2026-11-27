//! `atlas check` 对 `atlas.backend*` 的语义闸。
//!
//! 契约层只能核对字段形状；「status=ok 却没有 unit」这类跨字段错误
//! 必须由语义层拦下，否则 `atlas check` 与 `atlas backend check` 会
//! 对同一份产物给出相反结论。

use atlas_check::{check_artifact, check_artifact_auto};
use serde_json::{json, Value};

const RESULT_RULE: &str = "lint:backend.result_semantic_contract";
const MANIFEST_RULE: &str = "lint:backend.manifest_semantic_contract";

fn result_with(unit: Option<&str>) -> Value {
    let mut artifact = json!({
        "schema": "atlas.backend_result/1",
        "identity": {
            "backend": "toy",
            "quantity": "corpus.line_count",
            "pathway": "file",
            "model": "m"
        },
        "status": "ok",
        "value": 3,
        "provenance": {"backend": "toy"}
    });
    if let Some(unit) = unit {
        artifact["unit"] = json!(unit);
    }
    artifact
}

#[test]
fn ok_result_without_unit_is_rejected_by_the_semantic_gate() {
    let report = check_artifact("backend_result", &result_with(None));
    assert!(!report.ok);
    let entry = report
        .checks
        .iter()
        .find(|check| check.name == RESULT_RULE)
        .expect("backend 语义规则必须被执行");
    assert!(!entry.ok);
    assert!(
        entry.details.iter().any(|detail| detail.contains("unit")),
        "{:?}",
        entry.details
    );
}

#[test]
fn ok_result_with_value_and_unit_passes_the_semantic_gate() {
    let report = check_artifact("backend_result", &result_with(Some("count")));
    let entry = report
        .checks
        .iter()
        .find(|check| check.name == RESULT_RULE)
        .expect("backend 语义规则必须被执行");
    assert!(entry.ok, "{:?}", entry.details);
    assert!(report.ok, "{:?}", report.checks);
}

#[test]
fn auto_detection_applies_the_backend_rule() {
    let report = check_artifact_auto(&result_with(None));
    assert!(report
        .checks
        .iter()
        .any(|check| check.name == RESULT_RULE && !check.ok));
}

#[test]
fn manifest_without_capabilities_is_rejected() {
    let manifest = json!({
        "schema": "atlas.backend/1",
        "id": "toy",
        "kind": "python",
        "transport": {"kind": "exec", "command": ["python3", "toy.py"]},
        "capabilities": []
    });
    let report = check_artifact("backend", &manifest);
    let entry = report
        .checks
        .iter()
        .find(|check| check.name == MANIFEST_RULE)
        .expect("backend 语义规则必须被执行");
    assert!(!entry.ok);
    assert!(
        entry
            .details
            .iter()
            .any(|detail| detail.contains("capabilities")),
        "{:?}",
        entry.details
    );
}
