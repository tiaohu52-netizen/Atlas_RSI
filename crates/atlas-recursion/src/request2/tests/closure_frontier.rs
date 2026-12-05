//! 能力闭包与测量基前沿的测试：R0 投影、R3 闭包消耗与测量基覆盖。

use super::*;

#[test]
fn r0_covered_is_quiet() {
    let report = next_round_2(None, &request(&["R0"]));
    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
}

#[test]
fn r0_scope_does_not_consume_r3_closure_frontier() {
    let mut req = request(&["R0"]);
    req.closure = Some(truncated_closure());

    let report = next_round_2(None, &req);

    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
}

#[test]
fn r3_scope_consumes_closure_frontier_once_even_with_r0() {
    let mut r3 = request(&["R3"]);
    r3.closure = Some(truncated_closure());
    attest_r3(&mut r3);
    let r3_report = next_round_2(None, &r3);
    assert!(!r3_report.convergence.converged);
    assert_eq!(
        r3_report
            .gaps
            .iter()
            .filter(|gap| gap.kind == "closure_truncated")
            .count(),
        1
    );

    let mut both = request(&["R0", "R3"]);
    both.closure = r3.closure;
    attest_r3(&mut both);
    let both_report = next_round_2(None, &both);
    assert!(!both_report.convergence.converged);
    assert_eq!(
        both_report
            .gaps
            .iter()
            .filter(|gap| gap.kind == "closure_truncated")
            .count(),
        1
    );
    assert!(both_report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
}

#[test]
fn r3_does_not_converge_without_measurement_basis_for_targets() {
    let mut req = request(&["R3"]);
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["atlas.value.json/1".into()],
            operations: vec![],
            max_depth: 1,
            max_nodes: 1,
        },
    ));
    attest_r3(&mut req);
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
}

/// 声明 R3 但既无 closure 也无测量基请求：核必须如实产出具名缺口，且这份
/// 「诚实缺失」报告没有能力主张，缺 attestation 也要通过违例核（fail-closed
/// 只针对有主张的报告）。
#[test]
fn r3_with_no_capability_claim_reports_missing_honestly() {
    let report = next_round_2(None, &request(&["R3"]));
    assert!(!report.convergence.converged);
    assert_eq!(report.gaps[0].kind, "closure_missing");
    assert_eq!(report.actions[0].kind, "refresh_closure");
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_missing"));
    assert!(crate::recursion_violations_2(&report).is_empty());
}

#[test]
fn r3_converges_when_catalog_bound_basis_covers_targets() {
    let operation = atlas_capability::OperationSpec {
        id: "test.metric".into(),
        component: "test".into(),
        inputs: vec![atlas_capability::OperationPort {
            role: "value".into(),
            schema: "l1.metric/1".into(),
            required: true,
            value: None,
        }],
        constraints: vec![],
        output_schema: "metric/1".into(),
        read_only: true,
        deterministic: true,
    };
    let mut req = request(&["R3"]);
    req.measurement_targets = vec!["metric/1".into()];
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["l1.metric/1".into()],
            operations: vec![operation.clone()],
            max_depth: 4,
            max_nodes: 8,
        },
    ));
    req.measurement_basis_request = Some(atlas_capability::MeasurementBasisRequest {
        schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.metric/1".into()],
        targets: vec!["metric/1".into()],
        operations: vec![operation.clone()],
        exact_limit: 4,
    });
    req.catalog_attestation = Some(crate::CatalogAttestation {
        catalog_digest: format!("sha256:{}", "a".repeat(64)),
        composition_digest: format!("sha256:{}", "b".repeat(64)),
        approved_compositions: vec![],
        operations: vec![operation],
    });

    let report = next_round_2(None, &req);

    assert!(report.convergence.converged, "{:?}", report.gaps);
    assert_eq!(
        report
            .measurement_basis
            .as_ref()
            .map(|basis| basis.complete),
        Some(true)
    );
    assert!(
        report.measurement_basis.as_ref().unwrap().plan["metric/1"]
            .nodes
            .len()
            > 0
    );
    assert!(recursion_violations_2(&report).is_empty());
}

#[test]
fn r3_measurement_basis_must_cover_the_declared_targets() {
    let mut req = request(&["R3"]);
    req.closure = Some(atlas_capability::capability_closure(
        &atlas_capability::CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["atlas.value.json/1".into()],
            operations: vec![],
            max_depth: 1,
            max_nodes: 1,
        },
    ));
    req.measurement_targets = vec!["metric".into()];
    req.measurement_basis_request = Some(atlas_capability::MeasurementBasisRequest {
        schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.metric/1".into()],
        targets: vec!["different.target/1".into()],
        operations: vec![],
        exact_limit: 4,
    });
    attest_r3(&mut req);
    let report = next_round_2(None, &req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "measurement_basis_incomplete"));
}
