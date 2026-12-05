//! K14 接入测试：闭式参照全部手算（Strassen 指数、Higham 因子），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::mmcomplex::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

#[test]
fn complexity_laws_match_hand_values() {
    assert_eq!(classical_flops(2).unwrap(), 16.0);
    assert!((strassen_exponent().unwrap() - 2.807354922057604).abs() < 1e-15);
    assert!((strassen_order(2).unwrap() - 7.0).abs() < 1e-12);
    assert_eq!(strassen_error_factor(8).unwrap(), 8.0);
    assert!((OMEGA_BEST_KNOWN - 2.3728596).abs() < 1e-12);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_mmcomplex(&serde_json::from_value(json!({"n": 8})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.classical_flops, 1024.0);
    assert_eq!(reading.strassen_error_factor, 8.0);
    assert!(reading.speedup_ratio < 1.0);
    match evaluate_mmcomplex(&serde_json::from_value(json!({"n": 0})).unwrap()) {
        Err(MmComplexError::Undetermined(reason)) => {
            assert!(reason.contains("n_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_mmcomplex(&serde_json::from_value(json!({"n": 8})).unwrap()).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["classical_flops"].as_str(), Some("mm_classical_flops"));
    assert_eq!(bindings["strassen_order"].as_str(), Some("mm_strassen_order"));
    assert_eq!(
        bindings["strassen_exponent"].as_str(),
        Some("mm_strassen_exponent")
    );
    assert_eq!(
        bindings["strassen_error_factor"].as_str(),
        Some("mm_strassen_error_factor")
    );
    assert_eq!(bindings["speedup_ratio"].as_str(), Some("mm_speedup_ratio"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "mm_classical_flops",
        "mm_strassen_order",
        "mm_strassen_exponent",
        "mm_strassen_error_factor",
        "mm_speedup_ratio",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.classical_flops,
        scalar("mm_classical_flops", &[Value::Scalar(8.0)]),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.strassen_order,
        scalar("mm_strassen_order", &[Value::Scalar(8.0)]),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.strassen_exponent,
        scalar("mm_strassen_exponent", &[]),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.speedup_ratio,
        scalar(
            "mm_speedup_ratio",
            &[
                Value::Scalar(reading.strassen_order),
                Value::Scalar(reading.classical_flops)
            ]
        ),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn complexity_matches_independent_oracle_across_sizes() {
    // 手算闭式真值：n = 2^k ⇒ 经典 2n³、Strassen 7^k、误差因子 n；不取自被测实现。
    for (n, classical, strassen) in [
        (1u32, 2.0f64, 1.0f64),
        (2, 16.0, 7.0),
        (4, 128.0, 49.0),
        (8, 1024.0, 343.0),
        (16, 8192.0, 2401.0),
    ] {
        let reading =
            evaluate_mmcomplex(&serde_json::from_value(json!({"n": n})).unwrap()).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        approx(reading.classical_flops, classical, 1e-12);
        approx(reading.strassen_order, strassen, 1e-12);
        approx(reading.strassen_error_factor, n as f64, 1e-12);
        approx(reading.speedup_ratio, strassen / classical, 1e-12);
        approx(reading.strassen_exponent, 2.807354922057604, 1e-12);
        assert_eq!(reading.omega_best_known, OMEGA_BEST_KNOWN);
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n = 0：定义域外（log n 无定义），不得回退手写算式或补默认值。
    for err in [
        classical_flops(0).unwrap_err(),
        strassen_order(0).unwrap_err(),
        strassen_error_factor(0).unwrap_err(),
    ] {
        assert!(matches!(err, MmComplexError::Undetermined(_)), "{err:?}");
        assert!(err.reason().contains("n_invalid"), "{err:?}");
    }
    // n 是 u32，非有限值无法经 JSON 抵达；定义域守卫即此 crate 的负例面。
    let err = evaluate_mmcomplex(&serde_json::from_value(json!({"n": 0})).unwrap()).unwrap_err();
    assert!(matches!(err, MmComplexError::Undetermined(_)), "{err:?}");
}
