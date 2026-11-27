//! K40 接入测试：闭式参照全部手算（FFT/WHT/NTT 精确计数），独立于被测实现。

use serde_json::json;

use crate::fftcount::*;

fn request(body: serde_json::Value) -> FftExactCountRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn fft_counts_match_hand_values() {
    // n = 8 ⇒ log₂n = 3；butterfly = (8/2)·3 = 12；乘法 = 12；加法 = 8·3 = 24。
    assert!(is_power_of_two(8));
    assert_eq!(log2_exact(8), 3.0);
    assert_eq!(fft_butterfly_count(8), 12.0);
    assert_eq!(fft_complex_multiplications(8), 12.0);
    assert_eq!(fft_complex_additions(8), 24.0);
    // n = 1024 ⇒ log₂n = 10；butterfly = 512·10 = 5120；加法 = 1024·10 = 10240。
    assert_eq!(fft_butterfly_count(1024), 5120.0);
    assert_eq!(fft_complex_additions(1024), 10240.0);
}

#[test]
fn wht_counts_match_hand_values() {
    // n = 8：butterfly = 12；乘法 = 0；加法 = 24；舍入增长 = 3u。
    let reading = evaluate_fft_exact_count(&request(json!({
        "n": 8, "transform": "wht", "u": 1e-16
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.butterfly_count, 12.0);
    assert_eq!(reading.complex_multiplications, 0.0);
    assert_eq!(reading.complex_additions, 24.0);
    assert!((reading.rounding_growth - 3e-16).abs() < 1e-30);
    assert_eq!(reading.modulus, None);
}

#[test]
fn ntt_modulus_condition_is_checked() {
    // n = 8 ⇒ 2n = 16；q = 17 ⇒ 17 % 16 = 1 ⇒ ready，且舍入增长为 0（精确模算术）。
    let reading = evaluate_fft_exact_count(&request(json!({
        "n": 8, "transform": "ntt", "modulus": 17
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.modulus, Some(17));
    assert_eq!(reading.rounding_growth, 0.0);
    assert_eq!(reading.butterfly_count, 12.0);
    assert_eq!(reading.complex_multiplications, 12.0);
    assert_eq!(reading.complex_additions, 24.0);
    // q = 16 ⇒ 16 % 16 = 0 ⇒ undetermined。
    match evaluate_fft_exact_count(&request(json!({
        "n": 8, "transform": "ntt", "modulus": 16
    }))) {
        Err(FftExactCountError::Undetermined(reason)) => {
            assert!(reason.contains("ntt_modulus_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn fft_evaluate_and_honest_boundaries() {
    // n = 8, u = 1e-16 ⇒ 舍入增长 = 3e-16。
    let reading = evaluate_fft_exact_count(&request(json!({
        "n": 8, "transform": "fft", "u": 1e-16
    })))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.butterfly_count, 12.0);
    assert_eq!(reading.complex_multiplications, 12.0);
    assert_eq!(reading.complex_additions, 24.0);
    assert!((reading.rounding_growth - 3e-16).abs() < 1e-30);

    // n = 3 不是 2 的幂 ⇒ undetermined。
    match evaluate_fft_exact_count(&request(json!({
        "n": 3, "transform": "fft", "u": 1e-16
    }))) {
        Err(FftExactCountError::Undetermined(reason)) => {
            assert!(reason.contains("n_not_power_of_two"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // n = 0 ⇒ undetermined。
    match evaluate_fft_exact_count(&request(json!({
        "n": 0, "transform": "fft", "u": 1e-16
    }))) {
        Err(FftExactCountError::Undetermined(reason)) => {
            assert!(reason.contains("n_not_power_of_two"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 未知 transform ⇒ undetermined。
    match evaluate_fft_exact_count(&request(json!({
        "n": 8, "transform": "dst", "u": 1e-16
    }))) {
        Err(FftExactCountError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_transform"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺字段 ⇒ missing。
    match evaluate_fft_exact_count(&request(json!({"transform": "fft", "u": 1e-16}))) {
        Err(FftExactCountError::Missing(reason)) => assert!(reason.contains("n_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_fft_exact_count(&request(json!({"n": 8, "u": 1e-16}))) {
        Err(FftExactCountError::Missing(reason)) => {
            assert!(reason.contains("transform_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
