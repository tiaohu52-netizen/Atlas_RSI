//! K35 接入测试：闭式参照全部手算（FFT 代价、指数收敛率、Gibbs 常数）。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::fft::*;

#[test]
fn fft_laws_match_hand_values() {
    // n=8 ⇒ (8/2)·3 = 12。
    assert_eq!(fft_flops(8).unwrap(), 12.0);
    assert!((spectral_error_bound(4, 0.5).unwrap() - (-2.0f64).exp()).abs() < 1e-15);
    assert!((GIBBS_OVERSHOOT - 0.0894898722360836).abs() < 1e-15);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_fft(&serde_json::from_value(json!({"n": 8, "rate_constant": 0.5})).unwrap())
        .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.fft_flops, 12.0);
    // e^{−cn}：n=8, c=0.5 ⇒ e^{−4}。
    assert!((reading.spectral_error_bound.unwrap() - (-4.0f64).exp()).abs() < 1e-15);
    assert!((reading.dealiasing_modes - 16.0 / 3.0).abs() < 1e-15);
    match evaluate_fft(&serde_json::from_value(json!({"n": 0})).unwrap()) {
        Err(FftError::Undetermined(reason)) => assert!(reason.contains("n_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading =
        evaluate_fft(&serde_json::from_value(json!({"n": 8, "rate_constant": 0.5})).unwrap())
            .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["fft_flops"].as_str(), Some("fft_flops"));
    assert_eq!(bindings["spectral_error_bound"].as_str(), Some("fft_spectral_error"));
    assert_eq!(bindings["dealiasing_modes"].as_str(), Some("fft_dealiasing_modes"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["fft_flops", "fft_spectral_error", "fft_dealiasing_modes"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_flops = match lib.eval("fft_flops", &[Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("fft_flops 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.fft_flops, formula_flops, "生产值必须来自公式求值器");
    let formula_dealias = match lib.eval("fft_dealiasing_modes", &[Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("fft_dealiasing_modes 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.dealiasing_modes, formula_dealias);
}

#[test]
fn fft_laws_match_independent_oracle_across_sizes() {
    // 手算闭式真值：(n/2)log₂n 与 e^{−cn}，不取自被测实现。
    for (n, flops) in [(1u32, 0.0f64), (4, 4.0), (16, 32.0)] {
        let reading = evaluate_fft(&serde_json::from_value(json!({"n": n})).unwrap()).unwrap();
        assert_eq!(reading.status, "ready");
        assert!((reading.fft_flops - flops).abs() < 1e-12, "n={n}");
        assert!(reading.spectral_error_bound.is_none());
    }
    assert!((spectral_error_bound(2, 1.0).unwrap() - (-2.0f64).exp()).abs() < 1e-15);
    assert!((spectral_error_bound(10, 0.1).unwrap() - (-1.0f64).exp()).abs() < 1e-15);
    // 2/3 dealiasing：n=9 ⇒ 6；n=3 ⇒ 2。
    let reading = evaluate_fft(&serde_json::from_value(json!({"n": 9})).unwrap()).unwrap();
    assert_eq!(reading.dealiasing_modes, 6.0);
    let reading = evaluate_fft(&serde_json::from_value(json!({"n": 3})).unwrap()).unwrap();
    assert_eq!(reading.dealiasing_modes, 2.0);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    assert!(matches!(fft_flops(0), Err(FftError::Undetermined(_))));
    assert!(matches!(spectral_error_bound(0, 0.5), Err(FftError::Undetermined(_))));
    for bad_c in [0.0, -1.0] {
        let err = spectral_error_bound(8, bad_c).unwrap_err();
        assert!(matches!(err, FftError::Undetermined(_)), "c={bad_c} 应 undetermined，得 {err:?}");
    }
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验有限性守卫。
    assert!(matches!(spectral_error_bound(8, f64::NAN), Err(FftError::Undetermined(_))));
    assert!(matches!(spectral_error_bound(8, f64::INFINITY), Err(FftError::Undetermined(_))));
}
