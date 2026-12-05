//! K50 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};

use crate::rwalk::*;

fn request(lambda2: f64, n: u32) -> RwalkRequest {
    RwalkRequest { n, lambda2 }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_rwalk(&request(0.5, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["spectral_gap"].as_str(), Some("rwalk_spectral_gap"));
    assert_eq!(
        bindings["relaxation_time"].as_str(),
        Some("rwalk_relaxation_time")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["rwalk_spectral_gap", "rwalk_relaxation_time"] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str| -> f64 {
        match lib.eval(name, &[Value::Scalar(0.5)]).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.spectral_gap,
        scalar("rwalk_spectral_gap"),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.relaxation_time,
        scalar("rwalk_relaxation_time"),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn rwalk_matches_independent_oracle_across_lambda2() {
    for lambda2 in [0.0f64, 0.25, 0.5, 0.9] {
        let reading = evaluate_rwalk(&request(lambda2, 1)).unwrap();
        // 独立手算闭式真值：γ = 1 − λ₂，弛豫时间 = 1/γ，不取自被测实现。
        let gap = 1.0 - lambda2;
        assert_eq!(reading.spectral_gap, gap, "lambda2={lambda2}");
        assert_eq!(reading.relaxation_time, 1.0 / gap, "lambda2={lambda2}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [-0.1f64, 1.5, f64::NAN, f64::INFINITY] {
        let err = evaluate_rwalk(&request(bad, 1)).unwrap_err();
        assert!(matches!(err, RwalkError::Undetermined(_)), "λ₂={bad} ⇒ {err:?}");
    }
    let err = evaluate_rwalk(&request(0.5, 0)).unwrap_err();
    assert!(matches!(err, RwalkError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // λ₂ = 1 ⇒ γ = 0：弛豫时间没有定义，求值器报除零 ⇒ Undetermined，不输出 inf。
    let err = evaluate_rwalk(&request(1.0, 1)).unwrap_err();
    assert!(matches!(err, RwalkError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("rwalk_relaxation_time"), "{err:?}");
}
