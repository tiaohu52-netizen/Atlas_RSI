//! Unit result/transport/composition contract rules.

use super::*;

fn unit_transport_json() -> Value {
    json!({
        "schema": "atlas.unit_transport/1",
        "transport_id": "t1",
        "from_unit": "u1",
        "to_unit": "u2",
        "status": "comparable",
        "outcome": "approximate_within_tolerance",
        "difference": 0.0,
        "relative_difference": 0.0,
        "domain": "synthetic copy task",
        "transport_status": "validated",
        "validation_refs": ["work/transport_check.json"],
        "unexplained": []
    })
}

fn unit_composition_json() -> Value {
    json!({
        "schema": "atlas.unit_composition/1",
        "composition_id": "c1",
        "status": "composable",
        "value": 4.0,
        "components": [1.5, 2.5],
        "interaction": 0.0,
        "unexplained_residual": [],
        "warnings": [],
        "provenance": {}
    })
}

#[test]
fn unit_transport_legal_result_is_quiet() {
    let report = check_artifact("unit_transport", &unit_transport_json());
    assert!(entry_of(&report, ID_UNIT_TRANSPORT).ok);
}

#[test]
fn unit_transport_comparable_without_difference_is_flagged() {
    let mut value = unit_transport_json();
    value.as_object_mut().unwrap().remove("difference");
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);
}

#[test]
fn unit_transport_incomparable_must_be_consistent_and_carry_no_difference() {
    let mut value = unit_transport_json();
    value["status"] = json!("incomparable");
    value["outcome"] = json!("incomparable");
    value["reason"] = json!("quantity 两侧不同");
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);

    value.as_object_mut().unwrap().remove("difference");
    value.as_object_mut().unwrap().remove("relative_difference");
    let report = check_artifact("unit_transport", &value);
    assert!(entry_of(&report, ID_UNIT_TRANSPORT).ok);

    value["outcome"] = json!("exact_equivalent");
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);
}

#[test]
fn unit_transport_undetermined_must_not_carry_a_difference() {
    let mut value = unit_transport_json();
    value["status"] = json!("undetermined");
    value["outcome"] = json!("undetermined");
    value["reason"] = json!("sources not ok");
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);

    value.as_object_mut().unwrap().remove("difference");
    value.as_object_mut().unwrap().remove("relative_difference");
    let report = check_artifact("unit_transport", &value);
    assert!(entry_of(&report, ID_UNIT_TRANSPORT).ok);
}

#[test]
fn unit_transport_comparable_requires_validated_mapping() {
    let mut value = unit_transport_json();
    value["transport_status"] = json!("proposed");
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);

    value["transport_status"] = json!("validated");
    value["validation_refs"] = json!([]);
    let report = check_artifact("unit_transport", &value);
    assert_rule_fired(&report, ID_UNIT_TRANSPORT);
}

#[test]
fn unit_composition_legal_result_is_quiet() {
    let report = check_artifact("unit_composition", &unit_composition_json());
    assert!(entry_of(&report, ID_UNIT_COMPOSITION).ok);
}

#[test]
fn unit_composition_value_must_recompute_from_components() {
    let mut value = unit_composition_json();
    value["value"] = json!(9.0);
    let report = check_artifact("unit_composition", &value);
    assert_rule_fired(&report, ID_UNIT_COMPOSITION);

    value["value"] = json!(4.5);
    value.as_object_mut().unwrap().remove("interaction");
    let report = check_artifact("unit_composition", &value);
    assert_rule_fired(&report, ID_UNIT_COMPOSITION);
}

#[test]
fn unit_composition_requires_residual_field() {
    let mut value = unit_composition_json();
    value.as_object_mut().unwrap().remove("unexplained_residual");
    let report = check_artifact("unit_composition", &value);
    assert_rule_fired(&report, ID_UNIT_COMPOSITION);
}

#[test]
fn unit_composition_non_composable_must_not_carry_value() {
    let mut value = unit_composition_json();
    value["status"] = json!("undetermined");
    value["reason"] = json!("source partial");
    let report = check_artifact("unit_composition", &value);
    assert_rule_fired(&report, ID_UNIT_COMPOSITION);

    value.as_object_mut().unwrap().remove("value");
    let report = check_artifact("unit_composition", &value);
    assert!(entry_of(&report, ID_UNIT_COMPOSITION).ok);
}
