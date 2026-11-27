//! LP1 接入测试：四态诚实协议、status 归一化、投影数据流、见证协议。
//! 参照值全部手算，独立于被测实现。

use serde_json::json;

use crate::behavior_contract::*;

fn surface(level: &str, name: &str, status: &str, grades: &[&str]) -> AccessSurfaceDecl {
    AccessSurfaceDecl {
        level: Some(level.into()),
        surface: name.into(),
        status: status.into(),
        origin: Some("contract_author".into()),
        evidence_grades: grades.iter().map(|g| g.to_string()).collect(),
        cost: Default::default(),
    }
}

fn contract() -> BehaviorContract {
    let mut contract = BehaviorContract::new("demo_stateful_box", "synthetic:stateful-affine-box");
    contract.access.surfaces = vec![
        surface("L0", "L0", "available", &["synthetic_only"]),
        surface("L1", "L1", "unavailable", &[]),
        surface("L2", "L2", "undetermined", &[]),
        surface("L3", "L3", "available", &["synthetic_only"]),
        surface("L4", "L4", "unavailable", &[]),
    ];
    contract.ports = vec![
        Port {
            name: "x".into(),
            direction: "input".into(),
            shape: vec![ShapeAxis::Named("batch".into()), ShapeAxis::Named("feature".into())],
            dtype: "float32".into(),
            unit: "logit".into(),
            role: Some("data".into()),
            observability: None,
        },
        Port {
            name: "y".into(),
            direction: "output".into(),
            shape: vec![ShapeAxis::Named("batch".into()), ShapeAxis::Named("feature".into())],
            dtype: "float32".into(),
            unit: "logit".into(),
            role: Some("data".into()),
            observability: None,
        },
    ];
    contract.targets = vec![
        Target {
            quantity: "io_response".into(),
            required_level: "L3".into(),
            requires_model_access: Some(true),
            identifiability: Some("identifiable".into()),
        },
        Target {
            quantity: "hidden_bias_value".into(),
            required_level: "L1".into(),
            requires_model_access: Some(true),
            identifiability: Some("unknown".into()),
        },
        Target {
            quantity: "activation_norm".into(),
            required_level: "L2".into(),
            requires_model_access: Some(true),
            identifiability: None,
        },
        Target {
            quantity: "undeclared_quantity".into(),
            required_level: "L9".into(),
            requires_model_access: Some(true),
            identifiability: None,
        },
        Target {
            quantity: "training_data_membership".into(),
            required_level: "L3".into(),
            requires_model_access: Some(true),
            identifiability: Some("unidentifiable".into()),
        },
    ];
    contract
}

#[test]
fn project_marks_declared_usable_surfaces_answerable() {
    let projection = project(&contract());
    let verdict = projection
        .verdicts
        .iter()
        .find(|v| v.quantity == "io_response")
        .expect("io_response verdict");
    assert_eq!(verdict.status, "answerable", "{verdict:#?}");
    assert_eq!(verdict.required_level.as_deref(), Some("L3"));
    assert_eq!(verdict.evidence_ceiling, "synthetic_only");
    assert!(verdict.gaps.is_empty());
}

#[test]
fn project_never_defaults_undeclared_or_unavailable_surfaces() {
    let projection = project(&contract());
    // L1 不可用 ⇒ undetermined（不默认可用）。
    let hidden = projection
        .verdicts
        .iter()
        .find(|v| v.quantity == "hidden_bias_value")
        .unwrap();
    assert_eq!(hidden.status, "undetermined");
    assert_eq!(hidden.gaps[0].kind, "missing_surface");
    // L2 未确定 ⇒ undetermined。
    let activation = projection
        .verdicts
        .iter()
        .find(|v| v.quantity == "activation_norm")
        .unwrap();
    assert_eq!(activation.status, "undetermined");
    // L9 未声明 ⇒ undetermined + undeclared_surface。
    let undeclared = projection
        .verdicts
        .iter()
        .find(|v| v.quantity == "undeclared_quantity")
        .unwrap();
    assert_eq!(undeclared.status, "undetermined");
    assert_eq!(undeclared.gaps[0].kind, "undeclared_surface");
    // unidentifiable ⇒ undetermined（定义保留）。
    let membership = projection
        .verdicts
        .iter()
        .find(|v| v.quantity == "training_data_membership")
        .unwrap();
    assert_eq!(membership.status, "undetermined");
    assert_eq!(membership.gaps[0].kind, "unidentifiable");
}

#[test]
fn project_normalizes_status_at_the_capability_boundary() {
    let projection = project(&contract());
    let fragment = &projection.capability_request;
    assert_eq!(fragment.schema, "atlas.capability_request/1");
    // LP1 的 `available` 在边界归一化为 capability 的 `ready`。
    let l0 = fragment
        .surfaces
        .iter()
        .find(|s| s.surface == "L0")
        .expect("L0 surface");
    assert_eq!(l0.status, "ready", "available 必须归一化为 ready");
    let l3 = fragment.surfaces.iter().find(|s| s.surface == "L3").unwrap();
    assert_eq!(l3.status, "ready");
    // 不可用 / 未确定不被静默升级。
    let l1 = fragment.surfaces.iter().find(|s| s.surface == "L1").unwrap();
    assert_eq!(l1.status, "unavailable");
    let l2 = fragment.surfaces.iter().find(|s| s.surface == "L2").unwrap();
    assert_eq!(l2.status, "undetermined");
    // 本地判定把 available / ready / ok 都当可用。
    assert!(is_usable_status("available"));
    assert!(is_usable_status("ready"));
    assert!(is_usable_status("ok"));
    assert!(!is_usable_status("unavailable"));
    assert!(!is_usable_status("undetermined"));
}

#[test]
fn project_emits_capability_request_fragment_for_negotiate() {
    let projection = project(&contract());
    let fragment = &projection.capability_request;
    assert_eq!(fragment.id, "demo_stateful_box.negotiate");
    assert_eq!(fragment.targets.len(), 5);
    let io = fragment
        .targets
        .iter()
        .find(|t| t.quantity == "io_response")
        .unwrap();
    assert_eq!(io.required_surfaces, vec!["L3".to_string()]);
    assert_eq!(io.requires_model_access, Some(true));
    let membership = fragment
        .targets
        .iter()
        .find(|t| t.quantity == "training_data_membership")
        .unwrap();
    assert_eq!(membership.identifiability.as_deref(), Some("unidentifiable"));
    assert!(fragment.meta.contains_key("lp1_local_projection"));
}

#[test]
fn witness_without_adapter_is_needs_backend_with_computed_checks() {
    let mut contract = contract();
    contract.assertions = vec![Assertion {
        name: "shift_equivariance".into(),
        family: "metamorphic".into(),
        quantifiers: Some("forall_valid_inputs".into()),
        input_port: Some("x".into()),
        output_port: Some("y".into()),
        transform: Some("x + c".into()),
        relation: Some("max(abs(y_fup - y_src - c))".into()),
        predicate: None,
        tolerance: Some(ExprOrNumber::Number(1e-9)),
        witness_kind: None,
        on_unproven: "undetermined".into(),
    }];
    let request = WitnessRequest {
        contract,
        adapter_available: false,
        probe_results: Vec::new(),
    };
    let report = witness_contract(&request);
    assert_eq!(report.status, "needs_backend");
    assert!(!report.witnesses.is_empty());
    for witness in &report.witnesses {
        assert_eq!(witness.status, "needs_backend");
        let backend = witness.needs_backend.as_ref().expect("needs_backend 说明");
        assert!(backend.missing.contains("adapter"));
        assert!(backend.computed.contains("offline"));
    }
}

#[test]
fn witness_missing_tolerance_is_undetermined_not_zero() {
    let mut contract = contract();
    contract.assertions = vec![Assertion {
        name: "unbounded_difference".into(),
        family: "metamorphic".into(),
        quantifiers: Some("forall_valid_inputs".into()),
        input_port: Some("x".into()),
        output_port: Some("y".into()),
        transform: Some("x + c".into()),
        relation: Some("max(abs(y_fup - y_src))".into()),
        predicate: None,
        tolerance: None,
        witness_kind: None,
        on_unproven: "undetermined".into(),
    }];
    let request = WitnessRequest {
        contract,
        adapter_available: true,
        probe_results: vec![ProbeResult {
            probe: "p0".into(),
            assertion: "unbounded_difference".into(),
            residual: Some(0.25),
            predicate_value: None,
            detail: None,
        }],
    };
    let report = witness_contract(&request);
    let witness = &report.witnesses[0];
    assert_eq!(witness.status, "undetermined", "缺 tolerance ⇒ undetermined");
    assert_eq!(witness.uncertainty, "undetermined");
    assert!(witness.value.is_none(), "不补 0");
}

#[test]
fn witness_refutes_with_counterexample_when_residual_exceeds_tolerance() {
    let mut contract = contract();
    contract.assertions = vec![Assertion {
        name: "scale_equivariance".into(),
        family: "metamorphic".into(),
        quantifiers: Some("forall_valid_inputs".into()),
        input_port: Some("x".into()),
        output_port: Some("y".into()),
        transform: Some("x * k".into()),
        relation: Some("max(abs(y_fup - y_src * k))".into()),
        predicate: None,
        tolerance: Some(ExprOrNumber::Number(1e-9)),
        witness_kind: None,
        on_unproven: "undetermined".into(),
    }];
    let request = WitnessRequest {
        contract,
        adapter_available: true,
        probe_results: vec![
            ProbeResult {
                probe: "p0".into(),
                assertion: "scale_equivariance".into(),
                residual: Some(0.25),
                predicate_value: None,
                detail: None,
            },
            ProbeResult {
                probe: "p1".into(),
                assertion: "scale_equivariance".into(),
                residual: Some(1e-12),
                predicate_value: None,
                detail: None,
            },
        ],
    };
    let report = witness_contract(&request);
    assert_eq!(report.status, "refuted");
    let witness = &report.witnesses[0];
    assert_eq!(witness.status, "refuted");
    let counterexample = witness.counterexample.as_ref().expect("counterexample");
    assert_eq!(counterexample["probe"], "p0");
    assert_eq!(counterexample["residual"], json!(0.25));
    assert_eq!(counterexample["tolerance"], json!(1e-9));
}

#[test]
fn witness_supports_on_probes_but_never_proves_forall() {
    let mut contract = contract();
    contract.assertions = vec![Assertion {
        name: "shift_equivariance".into(),
        family: "metamorphic".into(),
        quantifiers: Some("forall_valid_inputs".into()),
        input_port: Some("x".into()),
        output_port: Some("y".into()),
        transform: Some("x + c".into()),
        relation: Some("max(abs(y_fup - y_src - c))".into()),
        predicate: None,
        tolerance: Some(ExprOrNumber::Number(1e-9)),
        witness_kind: None,
        on_unproven: "undetermined".into(),
    }];
    let request = WitnessRequest {
        contract,
        adapter_available: true,
        probe_results: vec![ProbeResult {
            probe: "p0".into(),
            assertion: "shift_equivariance".into(),
            residual: Some(1e-12),
            predicate_value: None,
            detail: None,
        }],
    };
    let report = witness_contract(&request);
    assert_eq!(report.status, "supported_on_probes");
    let witness = &report.witnesses[0];
    assert_eq!(witness.status, "supported_on_probes");
    assert_ne!(witness.status, "proved", "forall 永不 proved");
    assert!(witness
        .quantifier_note
        .as_deref()
        .unwrap_or_default()
        .contains("never proof"));
    assert!(witness.uncertainty.contains("bounded by tolerance"));
}

#[test]
fn witness_state_linked_assertion_keeps_internal_state_undetermined() {
    let mut contract = contract();
    contract.state_ops = vec![StateOp {
        op: "reset".into(),
        requires: vec!["L3".into()],
        postcondition: Some("reset_returns_to_initial".into()),
        observability: "io_only".into(),
        internal_state_equality: Some("undetermined".into()),
        determinism_bound: None,
    }];
    contract.assertions = vec![Assertion {
        name: "reset_returns_to_initial".into(),
        family: "state_postcondition".into(),
        quantifiers: None,
        input_port: None,
        output_port: None,
        transform: None,
        relation: None,
        predicate: Some("max(abs(y_after_reset - y_init)) <= tolerance".into()),
        tolerance: Some(ExprOrNumber::Number(1e-9)),
        witness_kind: None,
        on_unproven: "undetermined".into(),
    }];
    let request = WitnessRequest {
        contract,
        adapter_available: true,
        probe_results: vec![ProbeResult {
            probe: "p0".into(),
            assertion: "reset_returns_to_initial".into(),
            residual: None,
            predicate_value: Some(true),
            detail: None,
        }],
    };
    let report = witness_contract(&request);
    let witness = &report.witnesses[0];
    assert_eq!(witness.status, "supported_on_probes");
    assert_eq!(
        witness.internal_state_equality.as_deref(),
        Some("undetermined"),
        "io_only 黑盒内部状态不可观 ⇒ undetermined"
    );
}

#[test]
fn shape_and_unit_compatibility_are_checked_offline() {
    let port = Port {
        name: "x".into(),
        direction: "input".into(),
        shape: vec![ShapeAxis::Named("batch".into()), ShapeAxis::Named("feature".into())],
        dtype: "float32".into(),
        unit: "logit".into(),
        role: None,
        observability: None,
    };
    // rank 一致 ⇒ ok。
    assert!(shape_compatible(&json!([[1.0, 2.0, 3.0]]), &port).is_ok());
    // rank 不一致 ⇒ reject。
    let err = shape_compatible(&json!([1.0, 2.0, 3.0]), &port).unwrap_err();
    assert!(err.contains("rank 1 != declared 2"), "{err}");
    // unit 严格相等；logit != prob ⇒ reject。
    let mut prob = port.clone();
    prob.unit = "prob".into();
    let err = can_connect(&port, &prob).unwrap_err();
    assert!(err.contains("unit mismatch"), "{err}");
    // dtype opaque 兼容。
    let mut opaque = port.clone();
    opaque.dtype = "opaque".into();
    assert!(can_connect(&port, &opaque).is_ok());
}

#[test]
fn contract_round_trips_through_serde() {
    let contract = contract();
    let value = serde_json::to_value(&contract).expect("serialize");
    assert_eq!(value["schema"], "atlas.behavior_contract/1");
    let back: BehaviorContract = serde_json::from_value(value).expect("deserialize");
    assert_eq!(back, contract);
}

#[test]
fn offline_port_checks_report_unit_mismatch() {
    let mut contract = contract();
    contract.probes = vec![Probe {
        name: "p0".into(),
        bindings: std::collections::BTreeMap::from([("x".into(), json!([[1.0, 2.0, 3.0]]))]),
        constants: Default::default(),
        seed: None,
    }];
    // output y 的 unit 改成 prob，与 input x 的 logit 不兼容 ⇒ 边检查报 issue。
    contract.ports[1].unit = "prob".into();
    let issues = offline_port_checks(&contract);
    assert!(
        issues.iter().any(|issue| issue.contains("unit mismatch")),
        "{issues:?}"
    );
}

#[test]
fn error_enum_carries_reason() {
    let missing = BehaviorError::missing("no probes");
    assert_eq!(missing.reason(), "no probes");
    assert!(matches!(missing, BehaviorError::Missing(_)));
    let undetermined = BehaviorError::undetermined("no tolerance");
    assert!(matches!(undetermined, BehaviorError::Undetermined(_)));
    let backend = BehaviorError::needs_backend("no adapter");
    assert!(matches!(backend, BehaviorError::NeedsBackend(_)));
}
