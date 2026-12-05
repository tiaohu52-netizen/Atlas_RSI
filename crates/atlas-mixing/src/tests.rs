//! K34 接入测试：闭式参照全部手算（谱隙、Cheeger 界、conductance 下界）。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::mixing::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

#[test]
fn mixing_laws_match_hand_values() {
    assert_eq!(spectral_gap(0.5).unwrap(), 0.5);
    // Φ=0.5, π_min=0.01 ⇒ (1/0.25)·ln(100) = 4·4.605170185988092 = 18.420680743952367。
    let bound = mixing_time_bound(0.5, 0.01).unwrap();
    assert!((bound - 18.420680743952367).abs() < 1e-12, "{bound}");
    assert_eq!(conductance_lower_bound(0.5).unwrap(), 0.25);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_mixing(
        &serde_json::from_value(
            json!({"lambda2": 0.5, "conductance": 0.5, "pi_min": 0.01}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.spectral_gap, Some(0.5));
    assert!((reading.mixing_time_bound.unwrap() - 18.420680743952367).abs() < 1e-12);
    assert_eq!(reading.controlled, Some(true));

    let reading = evaluate_mixing(
        &serde_json::from_value(json!({"lambda2": 1.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.controlled, Some(false));
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_mixing(
        &serde_json::from_value(
            json!({"lambda2": 0.5, "conductance": 0.5, "pi_min": 0.01}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["spectral_gap"].as_str(), Some("mc_spectral_gap"));
    assert_eq!(bindings["mixing_time_bound"].as_str(), Some("mc_cheeger_bound"));
    assert_eq!(
        bindings["conductance_lower_bound"].as_str(),
        Some("mc_conductance_lower")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["mc_spectral_gap", "mc_cheeger_bound", "mc_conductance_lower"] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.spectral_gap,
        Some(scalar("mc_spectral_gap", &[Value::Scalar(0.5)])),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.mixing_time_bound,
        Some(scalar(
            "mc_cheeger_bound",
            &[Value::Scalar(0.5), Value::Scalar(0.01)]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.conductance_lower_bound,
        Some(scalar("mc_conductance_lower", &[Value::Scalar(0.5)])),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn mixing_matches_independent_oracle_across_facts() {
    // 谱隙：手算 1 − |λ₂|，不取自被测实现。
    for lambda2 in [0.0f64, 0.25, 0.5, 0.9, 1.0] {
        let reading = evaluate_mixing(
            &serde_json::from_value(json!({"lambda2": lambda2})).unwrap(),
        )
        .unwrap();
        let gap = 1.0 - lambda2;
        assert_eq!(reading.spectral_gap, Some(gap), "lambda2={lambda2}");
        assert_eq!(reading.conductance_lower_bound, Some(gap / 2.0));
        assert_eq!(reading.controlled, Some(gap > 0.0));
    }
    // Cheeger 界：手算 (1/Φ²)·ln(1/π_min)。
    for (phi, pi, expect) in [
        (0.5f64, 0.01f64, 18.420680743952367f64),
        (1.0, 0.5, 0.6931471805599453),
        (0.25, 0.1, 36.841361487904734),
        (2.0, 0.25, 0.34657359027997264),
    ] {
        let bound = mixing_time_bound(phi, pi).unwrap();
        approx(bound, expect, 1e-12);
        let reading = evaluate_mixing(
            &serde_json::from_value(json!({"conductance": phi, "pi_min": pi})).unwrap(),
        )
        .unwrap();
        approx(reading.mixing_time_bound.unwrap(), expect, 1e-12);
        assert_eq!(reading.spectral_gap, None);
        assert_eq!(reading.conductance_lower_bound, None);
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 定义域外：λ₂ < 0、Φ ≤ 0、π_min ≤ 0。
    let err = spectral_gap(-0.1).unwrap_err();
    assert!(matches!(err, MixingError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("lambda2_invalid"), "{err:?}");
    assert!(matches!(
        mixing_time_bound(0.0, 0.01),
        Err(MixingError::Undetermined(_))
    ));
    assert!(matches!(
        mixing_time_bound(0.5, 0.0),
        Err(MixingError::Undetermined(_))
    ));
    // 非有限输入：NaN / inf 不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            spectral_gap(bad),
            Err(MixingError::Undetermined(_))
        ));
        assert!(matches!(
            mixing_time_bound(bad, 0.01),
            Err(MixingError::Undetermined(_))
        ));
        assert!(matches!(
            mixing_time_bound(0.5, bad),
            Err(MixingError::Undetermined(_))
        ));
        assert!(matches!(
            conductance_lower_bound(bad),
            Err(MixingError::Undetermined(_))
        ));
    }
    // 请求路径同样如实：Φ = 0 ⇒ 顶层 Undetermined，不补默认 conductance。
    let err = evaluate_mixing(
        &serde_json::from_value(json!({"conductance": 0.0, "pi_min": 0.01})).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, MixingError::Undetermined(_)), "{err:?}");
}
