use super::*;
use crate::{
    next_round, AxisState, RecursionAction, RecursionBudget, RecursionGap, RecursionReport,
    RecursionRequest, RecursionScope, SpecState, TargetState, GAP_KINDS, SCOPE_AXIS_COVERAGE,
};
use serde_json::Map;
use std::collections::BTreeMap;

fn report_with_cast() -> RecursionReport {
    let mut axes = BTreeMap::new();
    axes.insert("depth".to_string(), "2".to_string());
    let request = RecursionRequest {
        schema: crate::SCHEMA_RECURSION_REQUEST.into(),
        id: "registry.test".into(),
        round: 1,
        prior_report: None,
        axes: vec![AxisState {
            name: "depth".into(),
            declared: vec!["1".into(), "2".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![TargetState {
            quantity: "metric".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![SpecState {
            spec_id: "s0".into(),
            spec_digest: format!("sha256:{}", "0".repeat(64)),
            axes: BTreeMap::from([("depth".to_string(), "1".to_string())]),
            status: "validated".into(),
        }],
        candidates: vec![SpecState {
            spec_id: "s1".into(),
            spec_digest: format!("sha256:{}", "0".repeat(64)),
            axes,
            status: "planned".into(),
        }],
        closure: None,
        scope: RecursionScope {
            kind: SCOPE_AXIS_COVERAGE.into(),
        },
        budget: RecursionBudget {
            max_actions: 8,
            max_new_specs: 4,
            max_measurements: 2,
        },
        meta: Map::new(),
    };
    next_round(&request)
}

#[test]
fn builtin_registry_is_valid() {
    let violations = registry_violations(&builtin_registry());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn builtin_registry_covers_every_builtin_kind() {
    let registry = builtin_registry();
    for kind in GAP_KINDS {
        assert!(
            registry
                .entries
                .iter()
                .any(|e| e.category == CATEGORY_GAP && e.kind == kind && e.builtin),
            "缺口 {kind} 必须内置登记"
        );
    }
    for kind in builtin_action_kinds() {
        assert!(
            registry
                .entries
                .iter()
                .any(|e| e.category == CATEGORY_ACTION && e.kind == kind && e.builtin),
            "动作 {kind} 必须内置登记"
        );
    }
}

#[test]
fn missing_builtin_kind_is_flagged() {
    let mut registry = builtin_registry();
    registry
        .entries
        .retain(|e| !(e.category == CATEGORY_ACTION && e.kind == "cast_spec"));
    let violations = registry_violations(&registry);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("cast_spec") && v.contains("未在注册表登记")),
        "{violations:?}"
    );
}

#[test]
fn duplicate_entry_is_flagged() {
    let mut registry = builtin_registry();
    let dup = registry.entries[0].clone();
    registry.entries.push(dup);
    let violations = registry_violations(&registry);
    assert!(
        violations.iter().any(|v| v.contains("重复登记")),
        "{violations:?}"
    );
}

#[test]
fn builtin_kind_not_marked_builtin_is_flagged() {
    let mut registry = builtin_registry();
    registry
        .entries
        .iter_mut()
        .find(|e| e.kind == "measure_spec")
        .unwrap()
        .builtin = false;
    let violations = registry_violations(&registry);
    assert!(
        violations.iter().any(|v| v.contains("必须标 builtin=true")),
        "{violations:?}"
    );
}

#[test]
fn report_with_builtin_kinds_passes() {
    let report = report_with_cast();
    assert!(!report.actions.is_empty());
    let violations = unregistered_kinds(&report, &builtin_registry());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn unregistered_action_kind_is_flagged() {
    let mut report = report_with_cast();
    report.actions.push(RecursionAction {
        kind: "teleport_spec".into(),
        subject: "spec:s9".into(),
        reason: "x".into(),
        remedy: "x".into(),
        expected_gain: 0.0,
    });
    let violations = unregistered_kinds(&report, &builtin_registry());
    assert!(
        violations
            .iter()
            .any(|v| v.contains("teleport_spec") && v.contains("未注册")),
        "{violations:?}"
    );
}

#[test]
fn unregistered_gap_kind_is_flagged() {
    let mut report = report_with_cast();
    report.gaps.push(RecursionGap {
        kind: "vibes_gap".into(),
        subject: "x".into(),
        detail: "x".into(),
        remedy: "x".into(),
    });
    let violations = unregistered_kinds(&report, &builtin_registry());
    assert!(
        violations
            .iter()
            .any(|v| v.contains("vibes_gap") && v.contains("未注册")),
        "{violations:?}"
    );
}

#[test]
fn registered_custom_kind_passes() {
    let mut report = report_with_cast();
    report.actions.push(RecursionAction {
        kind: "attack_proposition".into(),
        subject: "proposition:p1".into(),
        reason: "x".into(),
        remedy: "x".into(),
        expected_gain: 0.0,
    });
    // attack_proposition 是扩展内置动作，已在 builtin_registry 登记。
    let violations = unregistered_kinds(&report, &builtin_registry());
    assert!(violations.is_empty(), "{violations:?}");

    // 一个完全自定义的种类：未注册被拒，注册后放行。
    report.actions.push(RecursionAction {
        kind: "custom_probe".into(),
        subject: "x".into(),
        reason: "x".into(),
        remedy: "x".into(),
        expected_gain: 0.0,
    });
    assert!(!unregistered_kinds(&report, &builtin_registry()).is_empty());
    let mut registry = builtin_registry();
    registry.entries.push(RegistryEntry {
        kind: "custom_probe".into(),
        category: CATEGORY_ACTION.into(),
        handler: "external:custom.probe".into(),
        remedy_schema: "atlas.observation/1".into(),
        rule: "observe.record_semantic_contract".into(),
        builtin: false,
    });
    let violations = unregistered_kinds(&report, &registry);
    assert!(violations.is_empty(), "{violations:?}");
}
