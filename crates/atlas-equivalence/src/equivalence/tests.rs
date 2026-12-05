use super::*;

use atlas_formula::{library, Value as FormulaValue};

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
// ---------- A 路契约：闭式量的生产读数只经公式库求值 ----------

/// 取公式库的标量读数（测试侧 oracle 直接调库，不复用 crate 的 eval 助手）。
fn library_scalar(name: &str, args: &[FormulaValue]) -> f64 {
    match library().eval(name, args).expect("公式必须在库中登记") {
        Ok(FormulaValue::Scalar(value)) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

fn squash(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

/// 三个闭式量的读数与公式库逐位相同：同一公式、同一实参口径。
#[test]
fn closed_form_readings_are_library_values_bit_for_bit() {
    for (xp, xq) in [
        (&[1.0f64, 0.0][..], &[1.0f64, 1.0][..]),
        (&[0.3f64, -2.0, 5.0][..], &[0.3f64, -2.0, 4.0][..]),
    ] {
        let reading = forward_divergence(xp, xq).unwrap();
        let expected = library_scalar(
            "equiv_forward_divergence",
            &[
                FormulaValue::Vector(xp.to_vec()),
                FormulaValue::Vector(xq.to_vec()),
            ],
        );
        assert_eq!(reading.to_bits(), expected.to_bits(), "fd {xp:?} vs {xq:?}");
    }

    for (xhat, xstar) in [
        (&[1.0f64, 1.0][..], &[1.0f64, 0.0][..]),
        (&[0.25f64, 0.5, 0.75][..], &[1.0f64, 2.0, 3.0][..]),
    ] {
        let reading = forward_error(xhat, xstar).unwrap();
        let expected = library_scalar(
            "equiv_forward_error",
            &[
                FormulaValue::Vector(xhat.to_vec()),
                FormulaValue::Vector(xstar.to_vec()),
            ],
        );
        assert_eq!(reading.to_bits(), expected.to_bits(), "fe {xhat:?} vs {xstar:?}");
    }

    for (covered, total, missing) in [(6u64, 12u64, 4u64), (2, 4, 1), (5, 5, 0)] {
        let reading = coverage_ratio(covered, total, missing).unwrap();
        let expected = library_scalar(
            "equiv_coverage",
            &[
                FormulaValue::Scalar(covered as f64),
                FormulaValue::Scalar(total as f64),
                FormulaValue::Scalar(missing as f64),
            ],
        );
        assert_eq!(
            reading.to_bits(),
            expected.to_bits(),
            "coverage {covered}/{total}−{missing}"
        );
    }
}

/// 路径可区分的行为：旧手写实现用 zip 静默截断长度不匹配，公式求值器按形状拒绝。
#[test]
fn shape_mismatch_is_a_named_failure_not_a_truncated_reading() {
    assert!(
        matches!(
            forward_divergence(&[1.0, 0.0], &[1.0]),
            Err(EquivalenceError::Undetermined(_))
        ),
        "长度不匹配必须报 undetermined，不能静默截断"
    );
    assert!(
        matches!(
            forward_error(&[1.0, 0.0], &[1.0]),
            Err(EquivalenceError::Undetermined(_))
        ),
        "长度不匹配必须报 undetermined，不能静默截断"
    );
}

/// 路径可区分的行为：旧手写实现会把 NaN 当读数返回，公式库拒绝非有限实参。
#[test]
fn non_finite_inputs_are_named_failures_not_readings() {
    assert!(matches!(
        forward_divergence(&[f64::NAN, 0.0], &[1.0, 0.0]),
        Err(EquivalenceError::Undetermined(_))
    ));
    assert!(matches!(
        forward_error(&[f64::NAN], &[1.0]),
        Err(EquivalenceError::Undetermined(_))
    ));
}

/// 口径 guard 留在 crate 侧：零尺度 / 零分母 ⇒ undetermined（公式只表达定义域内数学）。
#[test]
fn domain_guards_survive_the_formula_path() {
    match forward_divergence(&[0.0, 0.0], &[0.0, 0.0]) {
        Err(EquivalenceError::Undetermined(reason)) => {
            assert!(reason.contains("zero_scale"), "{reason}");
        }
        other => panic!("零尺度必须报 zero_scale，得到 {other:?}"),
    }
    match forward_error(&[1.0], &[0.0]) {
        Err(EquivalenceError::Undetermined(reason)) => {
            assert!(reason.contains("zero_scale"), "{reason}");
        }
        other => panic!("零参照必须报 zero_scale，得到 {other:?}"),
    }
    match coverage_ratio(2, 4, 4) {
        Err(EquivalenceError::Undetermined(reason)) => {
            assert!(reason.contains("zero_denominator"), "{reason}");
        }
        other => panic!("total−missing=0 必须报 zero_denominator，得到 {other:?}"),
    }
    // missing > total：旧口径饱和归零 ⇒ 同一原因码（不放宽成负分母读数）
    match coverage_ratio(2, 4, 9) {
        Err(EquivalenceError::Undetermined(reason)) => {
            assert!(reason.contains("zero_denominator"), "{reason}");
        }
        other => panic!("missing > total 必须报 zero_denominator，得到 {other:?}"),
    }
}

/// provenance 只点名**真的经公式库求值**的公式；库外成分显式归入 crate_local_components。
#[test]
fn provenance_binds_only_the_formulas_that_are_evaluated() {
    let measurement = evaluate_divergence(&ready_declaration()).unwrap();
    assert_eq!(measurement.provenance["evaluator"], "atlas_formula");
    assert_eq!(
        measurement.provenance["formula_bindings"]["fd"],
        "equiv_forward_divergence"
    );
    assert_eq!(
        measurement.provenance["formula_bindings"]["fe"],
        "equiv_forward_error"
    );
    let declared: Vec<&str> = measurement.provenance["formulas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    assert_eq!(declared, ["equiv_forward_divergence", "equiv_forward_error"]);
    for local in [
        "equiv_backward_error_residual",
        "equiv_attribution",
        "equiv_bootstrap_ci",
        "equiv_sign_test_p",
    ] {
        assert!(
            !declared.contains(&local),
            "{local} 不在公式库里，不得列进 formulas"
        );
        assert!(
            measurement.provenance["crate_local_components"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value.as_str() == Some(local)),
            "{local} 应显式列在 crate_local_components"
        );
    }

    let coverage = evaluate_metamorphic_coverage(
        &["r1".into(), "r2".into()],
        &["additivity".into()],
        2,
        0,
        &[1e-12],
        Some(1e-8),
    )
    .unwrap();
    assert_eq!(coverage.provenance["evaluator"], "atlas_formula");
    assert_eq!(
        coverage.provenance["formula_bindings"]["coverage_ratio"],
        "equiv_coverage"
    );
    assert_eq!(
        coverage.provenance["formulas"],
        serde_json::json!(["equiv_coverage"])
    );
}

/// 生产路径锁：把 eval 调用换回手写同式，这条测试必须红。
/// 数值相等不足以区分「真经公式库求值」与「手写同式」——这里锁的是路径。
#[test]
fn production_path_evaluates_each_closed_form_through_the_library() {
    let source = squash(include_str!("../equivalence.rs"));
    for formula_id in [
        "equiv_forward_divergence",
        "equiv_forward_error",
        "equiv_coverage",
    ] {
        assert!(
            source.contains(&format!("eval_scalar({}{}{}", '"', formula_id, '"')),
            "生产路径没有按公式 id {formula_id} 求值（禁止手写影子算式）"
        );
    }
    for shadow in [
        "2.0*l2_norm(&sub(xp,xq))/(np+nq)",
        "l2_norm(&sub(xhat,xstar))/ns",
        "coveredasf64/denomasf64",
    ] {
        assert!(!source.contains(shadow), "生产源仍有手写算式 {shadow}");
    }
}
