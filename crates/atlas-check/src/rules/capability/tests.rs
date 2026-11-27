use super::*;

#[test]
fn incomplete_plan_is_rejected_by_the_check_rule() {
    let value = serde_json::json!({
        "schema": "atlas.capability_plan/1",
        "id": "p",
        "target_schema": "s.t",
        "inputs": [],
        "nodes": [],
        "roots": [],
        "complete": false,
        "missing": []
    });
    let violations = check_capability_plan(&value);
    assert!(!violations.is_empty());
    assert!(violations.iter().all(|item| item.rule_id == ID_CAPABILITY_PLAN_LAW));
}

fn basis_value() -> serde_json::Value {
    serde_json::json!({
        "schema": "atlas.measurement_basis/1",
        "required_l1": ["l1.a"],
        "covered_q": ["q1"],
        "uncovered_q": [],
        "complete": true,
        "approximation": {
            "method": "exact",
            "max_cover": 1,
            "ratio_symbol": "1",
            "ratio_value": 1.0,
            "exact_limit": 12
        },
        "plan": {
            "q1": {
                "schema": "atlas.capability_plan/1",
                "id": "basis-q1",
                "target_schema": "q1",
                "inputs": [{"name": "x", "schema": "l1.a"}],
                "nodes": [{
                    "id": "n1",
                    "operation": "op.q1.from.a",
                    "component": "test",
                    "inputs": {"x": "input:x"},
                    "output_schema": "q1",
                    "semantic_key": "op.q1.from.a|v1"
                }],
                "roots": ["cell:n1"],
                "complete": true,
                "missing": [],
                "meta": {}
            }
        },
        "meta": {}
    })
}

#[test]
fn sound_basis_passes() {
    assert!(check_plan_basis_coverage(&basis_value()).is_empty());
}

#[test]
fn basis_rejects_plan_inputs_outside_required_l1() {
    let mut value = basis_value();
    value["plan"]["q1"]["inputs"][0]["schema"] = serde_json::json!("l1.b");
    let text = check_plan_basis_coverage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("不在 required_l1"), "{text}");
}

#[test]
fn basis_rejects_inconsistent_completeness_and_ratio() {
    let mut value = basis_value();
    value["complete"] = serde_json::json!(false);
    value["uncovered_q"] = serde_json::json!([]);
    value["approximation"]["method"] = serde_json::json!("greedy");
    value["approximation"]["max_cover"] = serde_json::json!(2);
    value["approximation"]["ratio_value"] = serde_json::json!(1.0);
    let text = check_plan_basis_coverage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("complete=false"), "{text}");
    assert!(text.contains("greedy 近似比"), "{text}");
}

#[test]
fn basis_requires_a_reason_for_every_gap() {
    let mut value = basis_value();
    value["complete"] = serde_json::json!(false);
    value["uncovered_q"] = serde_json::json!([{"schema": "q9", "reason": ""}]);
    let text = check_plan_basis_coverage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("没有原因"), "{text}");
}

fn hypothesis_value() -> serde_json::Value {
    serde_json::json!({
        "schema": "atlas.semantic_hypothesis/1",
        "id": "h1",
        "phenomenon": "head0 ablation drops induction score",
        "control": "random head ablation",
        "counterfactual_prediction": "restoring head0 recovers the score",
        "pending_l1": [],
        "falsifiable_condition": "restore head0 and score stays low",
        "alternative_explanations": ["distributed redundancy"],
        "structure_ref": "crystal:induction_circuit",
        "structural_basis_stable": true,
        "status": "testable",
        "authority": "proposal",
        "provenance": "capability.hypothesize#session1"
    })
}

#[test]
fn sound_hypothesis_passes() {
    assert!(check_semantic_hypothesis_sound(&hypothesis_value()).is_empty());
}

#[test]
fn premature_hypothesis_masquerading_as_testable_is_rejected() {
    let mut value = hypothesis_value();
    value["structural_basis_stable"] = serde_json::json!(false);
    let text = check_semantic_hypothesis_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("重算"), "{text}");
}

#[test]
fn hypothesis_claiming_confirmed_authority_is_rejected() {
    let mut value = hypothesis_value();
    value["authority"] = serde_json::json!("confirmed");
    let text = check_semantic_hypothesis_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("不得冒充新发现"), "{text}");
}

// ---- capability.basis_cost_face_sound ----

fn cost_face_value() -> serde_json::Value {
    serde_json::json!({
        "schema": "atlas.basis_cost_face/1",
        "basis": basis_value(),
        "costs": {"l1.a": {"memory_gb": 2.0}},
        "cost_face": {"l1.a": {"memory_gb": 2.0}},
        "missing_taps": [],
        "complete": true,
        "provenance": "check-test"
    })
}

#[test]
fn sound_cost_face_passes() {
    assert!(check_basis_cost_face_sound(&cost_face_value()).is_empty());
}

#[test]
fn tampered_cost_face_is_rejected() {
    let mut value = cost_face_value();
    value["cost_face"]["l1.a"]["memory_gb"] = serde_json::json!(999.0);
    let violations = check_basis_cost_face_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("cost_face")), "{violations:?}");
}

#[test]
fn tampered_cost_face_complete_is_rejected() {
    let mut value = cost_face_value();
    value["complete"] = serde_json::json!(false);
    let violations = check_basis_cost_face_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("complete")), "{violations:?}");
}

#[test]
fn hidden_missing_cost_is_rejected() {
    let mut value = cost_face_value();
    value["costs"] = serde_json::json!({});
    value["cost_face"] = serde_json::json!({});
    let violations = check_basis_cost_face_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("missing_taps")), "{violations:?}");
}

#[test]
fn malformed_cost_face_is_rejected() {
    let violations =
        check_basis_cost_face_sound(&serde_json::json!({"schema": "atlas.basis_cost_face/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- capability.receipt_collection_sound ----

fn collection_receipt() -> atlas_capability::PlanReceipt {
    let value = serde_json::json!({
        "schema": "atlas.shared_plan_receipt/1",
        "plan": {
            "schema": "atlas.shared_plan/1",
            "id": "plan.two-hop",
            "globals": {},
            "nodes": [
                {"id": "sum", "operation": "arithmetic.add", "output_schema": "atlas.value.scalar/1",
                 "inputs": {"a": "global:a", "b": "global:b"}},
                {"id": "scaled", "operation": "arithmetic.scale", "output_schema": "atlas.value.scalar/1",
                 "inputs": {"value": "cell:sum", "factor": "global:a"}},
            ],
            "roots": ["scaled"],
        },
        "result": {
            "schema": "atlas.shared_plan_result/1",
            "id": "plan.two-hop",
            "complete": true,
            "evaluations": 2,
            "cache_hits": 0,
            "roots": ["scaled"],
            "steps": {
                "sum": {"status": "ready", "operation": "arithmetic.add",
                        "output": {"schema": "atlas.value.scalar/1", "value": 4.0}, "hit_kind": "computed"},
                "scaled": {"status": "ready", "operation": "arithmetic.scale",
                           "output": {"schema": "atlas.value.scalar/1", "value": 8.0}, "hit_kind": "computed"},
            },
        },
        "conditions": {"seed": "1"},
    });
    serde_json::from_value(value).expect("回执夹具应当可解析")
}

fn collection_from(sources: Vec<atlas_capability::ReceiptSource>) -> serde_json::Value {
    let request = atlas_capability::ReceiptCollectionRequest {
        schema: atlas_capability::SCHEMA_RECEIPT_COLLECTION_REQUEST.into(),
        sources,
        filter: atlas_capability::ReceiptFilter::default(),
        provenance: "check-test".into(),
    };
    let collection = atlas_capability::collect_receipts(request).expect("收集应当成功");
    serde_json::to_value(collection).expect("集合应当可序列化")
}

fn collection_value() -> serde_json::Value {
    collection_from(vec![atlas_capability::ReceiptSource {
        source_ref: "inline:a".into(),
        receipt: collection_receipt(),
    }])
}

fn messages(value: &serde_json::Value) -> String {
    check_receipt_collection_sound(value)
        .iter()
        .map(|item| item.message.clone())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn sound_receipt_collection_passes() {
    assert!(check_receipt_collection_sound(&collection_value()).is_empty());
}

#[test]
fn tampered_collection_counts_are_rejected() {
    let mut value = collection_value();
    value["counts"]["unique"] = serde_json::json!(5);
    let text = messages(&value);
    assert!(text.contains("counts"), "{text}");
    assert!(text.contains("计数不守恒"), "{text}");
}

#[test]
fn tampered_witness_digest_is_rejected() {
    let mut value = collection_value();
    value["witnesses"][0]["digest"] = serde_json::json!("0".repeat(64));
    assert!(messages(&value).contains("witness"), "{}", messages(&value));
}

#[test]
fn inflated_occurrences_are_rejected() {
    let mut value = collection_from(vec![
        atlas_capability::ReceiptSource {
            source_ref: "inline:a".into(),
            receipt: collection_receipt(),
        },
        atlas_capability::ReceiptSource {
            source_ref: "inline:b".into(),
            receipt: collection_receipt(),
        },
    ]);
    assert_eq!(value["witnesses"][0]["occurrences"], serde_json::json!(2));
    value["witnesses"][0]["occurrences"] = serde_json::json!(3);
    assert!(messages(&value).contains("witness"), "{}", messages(&value));
}

#[test]
fn claimed_store_verification_without_a_store_source_is_rejected() {
    let mut value = collection_value();
    value["witnesses"][0]["store_digest_verified"] = serde_json::json!(true);
    assert!(messages(&value).contains("witness"), "{}", messages(&value));
}

#[test]
fn hidden_rejected_source_is_rejected() {
    let mut broken = collection_receipt();
    broken.result.id = "other".into();
    let mut value = collection_from(vec![atlas_capability::ReceiptSource {
        source_ref: "inline:broken".into(),
        receipt: broken,
    }]);
    assert_eq!(value["rejected"].as_array().map(|items| items.len()), Some(1));
    value["rejected"] = serde_json::json!([]);
    assert!(messages(&value).contains("rejected"), "{}", messages(&value));
}

#[test]
fn malformed_receipt_collection_is_rejected() {
    let violations =
        check_receipt_collection_sound(&serde_json::json!({"schema": "atlas.receipt_collection/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

// ---- capability.basis_cost_selection_sound ----

fn select_op(id: &str, input: &str, output: &str) -> atlas_capability::OperationSpec {
    atlas_capability::OperationSpec {
        id: id.into(),
        component: "check-test".into(),
        inputs: vec![atlas_capability::OperationPort {
            role: "x".into(),
            schema: input.into(),
            required: true,
            value: None,
        }],
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

fn selection_value() -> serde_json::Value {
    let request = atlas_capability::BasisCostSelectRequest {
        schema: atlas_capability::SCHEMA_BASIS_COST_SELECT_REQUEST.into(),
        basis: atlas_capability::MeasurementBasisRequest {
            schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
            candidates: vec!["l1.a".into(), "l1.b".into()],
            targets: vec!["q1".into()],
            operations: vec![
                select_op("op.q1.a", "l1.a", "q1"),
                select_op("op.q1.b", "l1.b", "q1"),
            ],
            exact_limit: 12,
        },
        costs: std::collections::BTreeMap::from([
            ("l1.a".to_string(), serde_json::json!({"time": 5.0})),
            ("l1.b".to_string(), serde_json::json!({"time": 2.0})),
        ]),
        objective: "time".into(),
        budgets: std::collections::BTreeMap::new(),
        provenance: "check-test".into(),
    };
    let selection = atlas_capability::basis_cost_select(request).expect("选择应当成功");
    serde_json::to_value(selection).expect("选择应当可序列化")
}

#[test]
fn sound_cost_selection_passes() {
    let value = selection_value();
    assert_eq!(value["selected"], serde_json::json!(["l1.b"]));
    assert!(check_basis_cost_selection_sound(&value).is_empty());
}

#[test]
fn tampered_cost_selection_is_rejected() {
    let mut value = selection_value();
    value["selected"] = serde_json::json!(["l1.a"]);
    let text = selection_messages(&value);
    assert!(text.contains("selected"), "{text}");
}

#[test]
fn silently_priced_missing_cost_is_rejected() {
    let mut value = selection_value();
    value["request"]["costs"]["l1.b"] = serde_json::json!({});
    let text = selection_messages(&value);
    assert!(text.contains("unpriced"), "{text}");
}

fn selection_messages(value: &serde_json::Value) -> String {
    check_basis_cost_selection_sound(value)
        .iter()
        .map(|item| item.message.clone())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn malformed_cost_selection_is_rejected() {
    let violations = check_basis_cost_selection_sound(
        &serde_json::json!({"schema": "atlas.basis_cost_selection/1"}),
    );
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}
