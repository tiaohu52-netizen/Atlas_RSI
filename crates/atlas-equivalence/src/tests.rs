//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use serde_json::json;

use crate::equivalence::{
    evaluate_coverage_request, evaluate_divergence, CoverageRequest, ImplementationEquivalence,
    LinearSystem, PathDeclaration,
};
use crate::{EquivalenceError, SCHEMA_DIVERGENCE_MEASUREMENT};

fn path(algorithm: &str, gram: bool) -> PathDeclaration {
    PathDeclaration {
        algorithm: algorithm.into(),
        forms_gram: gram,
        orthogonalization: "householder".into(),
    }
}

fn system(xp: Vec<f64>, xq: Vec<f64>) -> LinearSystem {
    LinearSystem {
        a: vec![vec![2.0, 0.0], vec![0.0, 2.0]],
        b: vec![2.0, 4.0],
        xp,
        xq,
        xstar: None,
    }
}

fn declaration() -> ImplementationEquivalence {
    ImplementationEquivalence {
        schema: crate::SCHEMA_IMPLEMENTATION_EQUIVALENCE.into(),
        definition: "argmin ||Ax-b||_2".into(),
        path_a: path("householder", false),
        path_b: path("normal_equations", true),
        input_set: vec![system(vec![1.0, 0.0], vec![1.0, 1.0]); 20],
        reference_kind: "second_implementation".into(),
        reference_locator: None,
        tau_eta: Some(1e-6),
        tau_fd: Some(1e-6),
        eps_eq: Some(1e-3),
        alpha: Some(0.05),
        tol_relations: Some(1e-8),
        condition_manifest: None,
        vary_context: vec![],
        bootstrap: None,
    }
}

#[test]
fn divergence_json_round_trip() {
    let measurement = evaluate_divergence(&declaration()).expect("ready");
    let text = serde_json::to_string(&measurement).expect("serialize");
    let back: crate::equivalence::DivergenceMeasurement =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, measurement);
    assert_eq!(back.schema, SCHEMA_DIVERGENCE_MEASUREMENT);
}

#[test]
fn empty_input_set_is_missing() {
    match evaluate_divergence(&ImplementationEquivalence {
        input_set: vec![],
        ..declaration()
    }) {
        Err(EquivalenceError::Missing(reason)) => {
            assert!(reason.contains("input_set_absent"), "{reason}");
        }
        other => panic!("空输入集必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn absent_reference_is_undetermined() {
    let measurement = evaluate_divergence(&ImplementationEquivalence {
        reference_kind: "absent".into(),
        ..declaration()
    })
    .expect("ready-ish");
    assert_eq!(measurement.status, "undetermined");
    assert!(measurement
        .reasons
        .iter()
        .any(|r| r.contains("reference_missing")));
}

#[test]
fn zero_scale_is_undetermined() {
    match crate::equivalence::forward_divergence(&[0.0, 0.0], &[0.0, 0.0]) {
        Err(EquivalenceError::Undetermined(reason)) => {
            assert!(reason.contains("zero_scale"), "{reason}");
        }
        other => panic!("零尺度必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn coverage_json_round_trip() {
    let coverage = evaluate_coverage_request(&CoverageRequest {
        regions: vec!["r1".into(), "r2".into()],
        relations: vec!["additivity".into()],
        covered: 2,
        missing_region_pairs: 0,
        relation_deviations: vec![1e-12],
        tol: Some(1e-8),
    })
    .expect("ready");
    let text = serde_json::to_string(&coverage).expect("serialize");
    let back: crate::equivalence::MetamorphicCoverage =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, coverage);
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "schema": "atlas.implementation_equivalence/1",
        "definition": "argmin ||Ax-b||_2",
        "path_a": {"algorithm": "householder", "forms_gram": false, "orthogonalization": "householder"},
        "path_b": {"algorithm": "normal_equations", "forms_gram": true, "orthogonalization": "cholesky"},
        "input_set": [
            {"a": [[2.0, 0.0], [0.0, 2.0]], "b": [2.0, 4.0], "xp": [1.0, 0.0], "xq": [1.0, 1.0]}
        ],
        "reference_kind": "second_implementation",
        "tau_eta": 1e-6,
        "tau_fd": 1e-6,
        "eps_eq": 1e-3
    });
    let declaration: ImplementationEquivalence = serde_json::from_value(value).expect("deserialize");
    let measurement = evaluate_divergence(&declaration).expect("ready");
    assert_eq!(measurement.fd_sequence.len(), 1);
}

#[test]
fn verdict_is_recomputable_from_the_embedded_margin() {
    let measurement = evaluate_divergence(&declaration()).expect("ready");
    assert_eq!(measurement.eps_eq, Some(1e-3));
    assert!(
        crate::divergence_verdict_violations(&measurement).is_empty(),
        "{:?}",
        crate::divergence_verdict_violations(&measurement)
    );
}

#[test]
fn tampered_verdict_is_caught_by_the_recompute_kernel() {
    // fd = 2/(1+√2) ≈ 0.83 > eps=1e-3，自称等价 ⇒ 复算必红。
    let mut measurement = evaluate_divergence(&declaration()).expect("ready");
    measurement.equivalence_verdict = "empirical_equivalence_supported".into();
    let violations = crate::divergence_verdict_violations(&measurement);
    assert!(violations.iter().any(|message| message.contains("复算")), "{violations:?}");

    // 缺 eps_eq：verdict 无法复算 ⇒ 只能是 undetermined。
    let mut no_margin = evaluate_divergence(&declaration()).expect("ready");
    no_margin.eps_eq = None;
    no_margin.equivalence_verdict = "empirical_equivalence_supported".into();
    let violations = crate::divergence_verdict_violations(&no_margin);
    assert!(violations.iter().any(|message| message.contains("undetermined")), "{violations:?}");
}
