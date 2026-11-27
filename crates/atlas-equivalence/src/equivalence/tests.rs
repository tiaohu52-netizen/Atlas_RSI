use super::*;

fn system(xp: Vec<f64>, xq: Vec<f64>) -> LinearSystem {
    LinearSystem {
        a: vec![vec![2.0, 0.0], vec![0.0, 2.0]],
        b: vec![2.0, 4.0],
        xp,
        xq,
        xstar: None,
    }
}

#[test]
fn forward_divergence_closed_form() {
    // xp = (1,0), xq = (1,1)：fd = 2·1/(1+√2)
    let fd = forward_divergence(&[1.0, 0.0], &[1.0, 1.0]).unwrap();
    assert!((fd - 2.0 / (1.0 + 2.0f64.sqrt())).abs() < 1e-12);
    assert!(matches!(
        forward_divergence(&[0.0, 0.0], &[0.0, 0.0]),
        Err(EquivalenceError::Undetermined(_))
    ));
}

#[test]
fn forward_error_and_backward_residual() {
    let fe = forward_error(&[1.0, 1.0], &[1.0, 0.0]).unwrap();
    assert!((fe - 1.0).abs() < 1e-12);
    // A = 2I, xhat = (1,2), b = (2,4)：残差 0 ⇒ η=0
    let eta = backward_error_residual(&[vec![2.0, 0.0], vec![0.0, 2.0]], &[1.0, 2.0], &[2.0, 4.0])
        .unwrap();
    assert!(eta.abs() < 1e-12);
}

#[test]
fn sign_test_exact() {
    // M=10, S=0 ⇒ p = 2·0.5^10
    let p = sign_test_p(10, 0).unwrap();
    assert!((p - 2.0 * 0.5f64.powi(10)).abs() < 1e-12);
    assert!(matches!(
        sign_test_p(0, 0),
        Err(EquivalenceError::Undetermined(_))
    ));
}

#[test]
fn coverage_ratio_excludes_missing() {
    // covered=6, total=12, missing=4 ⇒ 6/8 = 0.75
    assert!((coverage_ratio(6, 12, 4).unwrap() - 0.75).abs() < 1e-12);
    assert!(matches!(
        coverage_ratio(0, 0, 0),
        Err(EquivalenceError::Undetermined(_))
    ));
}

fn ready_declaration() -> ImplementationEquivalence {
    ImplementationEquivalence {
        schema: crate::SCHEMA_IMPLEMENTATION_EQUIVALENCE.into(),
        definition: "argmin ||Ax-b||_2".into(),
        path_a: PathDeclaration {
            algorithm: "householder".into(),
            forms_gram: false,
            orthogonalization: "householder".into(),
        },
        path_b: PathDeclaration {
            algorithm: "normal_equations".into(),
            forms_gram: true,
            orthogonalization: "cholesky".into(),
        },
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
fn divergence_ready_with_margin() {
    let measurement = evaluate_divergence(&ready_declaration()).unwrap();
    assert!(measurement.fd_mean > 0.0);
    assert_eq!(measurement.eta_sequence_a.len(), 20);
    assert_eq!(measurement.equivalence_verdict, "non_equivalent");
}

#[test]
fn missing_margin_is_undetermined_but_keeps_fd() {
    let declaration = ImplementationEquivalence {
        eps_eq: None,
        ..ready_declaration()
    };
    let measurement = evaluate_divergence(&declaration).unwrap();
    assert_eq!(measurement.equivalence_verdict, "undetermined");
    assert!(measurement
        .reasons
        .iter()
        .any(|r| r.contains("missing_equivalence_margin")));
    // fd/η 仍可读
    assert!(measurement.fd_mean > 0.0);
}

#[test]
fn coverage_ready() {
    let coverage = evaluate_metamorphic_coverage(
        &["r1".into(), "r2".into()],
        &["additivity".into(), "invariance".into()],
        4,
        0,
        &[1e-12, 1e-12],
        Some(1e-8),
    )
    .unwrap();
    assert_eq!(coverage.status, "ready");
    assert!((coverage.coverage_ratio.unwrap() - 1.0).abs() < 1e-12);
}
