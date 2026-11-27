//! K41 接入测试：闭式参照全部手算（JL 维数、随机 SVD 样本量），独立于被测实现。

use serde_json::json;

use crate::sketch::*;

fn request(body: serde_json::Value) -> SketchComplexityRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn jl_dimension_matches_hand_value() {
    // n = 100，ε = 0.1 ⇒ 分母 = 0.01/2 − 0.001/3 = 0.004666666666666668。
    // 4·ln(100) = 18.420680743952367；d = ceil(18.420680743952367 / 0.004666666666666668) = 3948。
    let denominator = jl_denominator(0.1).unwrap();
    assert!((denominator - 0.004666666666666668).abs() < 1e-18);
    assert_eq!(jl_dimension(100, 0.1).unwrap(), 3948);
    assert_eq!(ACHLIOPTAS_NUMERATOR, 4.0);
}

#[test]
fn delta_aware_dimension_matches_hand_value() {
    // δ = 0.05 ⇒ ln(100/0.05) = ln(2000) = 7.600902459542082；
    // 4·ln(2000) = 30.403609838168328；d_δ = ceil(30.403609838168328 / 0.004666666666666668) = 6516。
    assert_eq!(jl_dimension_for_delta(100, 0.1, 0.05).unwrap(), 6516);
    // δ 越小时 d_δ 越大。
    assert!(jl_dimension_for_delta(100, 0.1, 0.01).unwrap() > 6516);
}

#[test]
fn random_svd_samples_is_k_plus_p() {
    assert_eq!(random_svd_samples(10, 5), 15);
    assert_eq!(random_svd_samples(1, 0), 1);
    assert_eq!(random_svd_samples(0, 7), 7);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_sketch_complexity(&request(json!({
        "n": 100, "epsilon": 0.1, "delta": 0.05, "k": 10, "p": 5
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.jl_dimension, 3948);
    assert_eq!(reading.jl_dimension_for_delta, 6516);
    assert_eq!(reading.random_svd_samples, 15);

    // ε = 0 ⇒ undetermined。
    match evaluate_sketch_complexity(&request(json!({
        "n": 100, "epsilon": 0.0, "delta": 0.05, "k": 10, "p": 5
    }))) {
        Err(SketchComplexityError::Undetermined(reason)) => {
            assert!(reason.contains("epsilon_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // ε = 1 ⇒ undetermined。
    match evaluate_sketch_complexity(&request(json!({
        "n": 100, "epsilon": 1.0, "delta": 0.05, "k": 10, "p": 5
    }))) {
        Err(SketchComplexityError::Undetermined(reason)) => {
            assert!(reason.contains("epsilon_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // n = 1 ⇒ undetermined。
    match evaluate_sketch_complexity(&request(json!({
        "n": 1, "epsilon": 0.1, "delta": 0.05, "k": 10, "p": 5
    }))) {
        Err(SketchComplexityError::Undetermined(reason)) => {
            assert!(reason.contains("n_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // δ = 0 ⇒ undetermined。
    match evaluate_sketch_complexity(&request(json!({
        "n": 100, "epsilon": 0.1, "delta": 0.0, "k": 10, "p": 5
    }))) {
        Err(SketchComplexityError::Undetermined(reason)) => {
            assert!(reason.contains("delta_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺字段 ⇒ missing。
    match evaluate_sketch_complexity(&request(json!({
        "epsilon": 0.1, "delta": 0.05, "k": 10, "p": 5
    }))) {
        Err(SketchComplexityError::Missing(reason)) => assert!(reason.contains("n_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
