//! 输出只补 quantity：其余身份由被取端口推导；声明了就必須与端口一致。

use atlas_compute::identity::{ObjectKind, Visibility};
use atlas_compute::{evaluate, Computation, ComputeStatus, Level, ValueIdentity};
use atlas_core::{Scope, Unit};
use serde_json::json;

fn computation(output: serde_json::Value) -> Computation {
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "identity-derivation",
        "inputs": [{"id": "reading", "role": "artifact", "unit": "count", "value": 7}],
        "objects": [
            {"id": "M", "kind": "model", "identity": {"architecture": "synthetic"}, "visibility": "white"},
            {"id": "D", "kind": "corpus", "identity": {"source": "fixture"}, "visibility": "white"}
        ],
        "nodes": [{
            "id": "pass", "op": "atlas.const", "level": "l2",
            "params": {"value": 7},
            "outputs": [{
                "name": "v",
                "identity": {
                    "unit": "count",
                    "estimator": "fixture.estimator",
                    "scope": "train",
                    "model": "M",
                    "corpus": "D"
                }
            }]
        }],
        "outputs": [output]
    }))
    .unwrap()
            }

#[test]
fn omitted_identity_fields_are_derived_from_the_port() {
    let calculation = computation(json!({
        "id": "o", "node": "pass", "port": "v", "quantity": "reading"
    }));
    assert!(
        calculation.violations().is_empty(),
        "{:?}",
        calculation.violations()
    );
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    let output = &result.outputs[0];
    assert_eq!(output.quantity, "reading");
    assert_eq!(output.unit, Some(Unit::Count));
    assert_eq!(output.estimator, "fixture.estimator");
    assert_eq!(output.scope, Scope::Train);
    assert_eq!(output.model.as_deref(), Some("M"));
    assert_eq!(output.corpus.as_deref(), Some("D"));
    // 回传结果必须与端口的完整身份一致。
    assert!(result.violations_against(&calculation).is_empty());
}

#[test]
fn declared_identity_still_must_match_the_port() {
    let calculation = computation(json!({
        "id": "o", "node": "pass", "port": "v", "quantity": "reading",
        "unit": "ratio", "estimator": "another.estimator"
    }));
    let violations = calculation.violations();
    assert!(
        violations.iter().any(|item| item.contains("unit")),
        "{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|item| item.contains("estimator") && item.contains("端口")),
        "{violations:?}"
    );
}

#[test]
fn a_derived_identity_is_a_full_value_identity() {
    let calculation = computation(json!({
        "id": "o", "node": "pass", "port": "v", "quantity": "reading"
    }));
    let identity: ValueIdentity = calculation.output_identity(&calculation.outputs[0]).unwrap();
    assert_eq!(identity.quantity.as_deref(), Some("reading"));
    assert_eq!(identity.unit, Unit::Count);
    assert_eq!(identity.scope, Scope::Train);
    assert_eq!(identity.model.as_deref(), Some("M"));
    // 有对象声明时，校验/消费方仍能看到引用可 ground。
    assert_eq!(calculation.objects[0].kind, ObjectKind::Model);
    assert_eq!(calculation.objects[0].visibility, Visibility::White);
    let _ = Level::L2;
}

#[test]
fn dispatch_packet_materializes_omitted_identity() {
    let calculation = computation(json!({
        "id": "o", "node": "pass", "port": "v", "quantity": "reading"
    }));
    let evaluation = atlas_compute::evaluate_with_values(&calculation).unwrap();
    let packet = atlas_compute::dispatch::build(&calculation, &evaluation);
    let serialized = serde_json::to_value(&packet).unwrap();
    let output = &serialized["computation"]["outputs"][0];
    assert_eq!(output["unit"], serde_json::json!("count"));
    assert_eq!(output["estimator"], serde_json::json!("fixture.estimator"));
    assert_eq!(output["scope"], serde_json::json!("train"));
    assert_eq!(output["model"], serde_json::json!("M"));
    // 原始计算包保持原样：补齐只发生在派发副本里。
    assert!(calculation.outputs[0].unit.is_none());
}

#[test]
fn output_measurement_context_survives_evaluation() {
    let calculation = computation(json!({
        "id": "o", "node": "pass", "port": "v", "quantity": "reading",
        "meta": {"measurement_context": {"eval_pos": [1, 2], "sample_id": "declared"}}
    }));
    let result = evaluate(&calculation).unwrap();
    assert_eq!(result.outputs[0].meta["measurement_context"], json!({"eval_pos": [1, 2], "sample_id": "declared"}));
}
