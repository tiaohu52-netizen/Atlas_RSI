//! K38 接入测试：闭式参照全部手算（一阶条件数型误差界），独立于被测实现。

use serde_json::json;

use crate::aderr::*;

fn request(body: serde_json::Value) -> AderrRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn forward_and_reverse_bounds_match_hand_values() {
    // Σκ = 1 + 2 + 3 = 6；u = 1e-16 ⇒ 前向 = 6e-16。
    assert_eq!(forward_error_bound(1e-16, 6.0), 6e-16);
    // 反向因子 0.5 ⇒ 反向 = 3e-16 < 前向 ⇒ 最优 reverse。
    assert_eq!(reverse_error_bound(1e-16, 6.0, 0.5), 3e-16);
    assert_eq!(optimal_mode(6e-16, 3e-16), "reverse");
    // 反向因子 2.0 ⇒ 反向 = 12e-16 > 前向 ⇒ 最优 forward。
    assert_eq!(reverse_error_bound(1e-16, 6.0, 2.0), 12e-16);
    assert_eq!(optimal_mode(6e-16, 12e-16), "forward");
    // 相等 ⇒ forward（不严格小于则取前向）。
    assert_eq!(optimal_mode(6e-16, 6e-16), "forward");
}

#[test]
fn reverse_factor_must_be_declared_and_one_matches_forward() {
    // 缺失 ⇒ missing，不默认 1.0。
    match evaluate_aderr(&request(json!({
        "op_conditions": [1.0, 2.0, 3.0], "u": 1e-16, "n_ops": 3
    }))) {
        Err(AderrError::Missing(reason)) => {
            assert!(reason.contains("reverse_factor"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    // 显式声明 1.0 时反向界与前向相同。
    let reading = evaluate_aderr(&request(json!({
        "op_conditions": [1.0, 2.0, 3.0], "u": 1e-16, "n_ops": 3,
        "reverse_factor": 1.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.reverse_factor, 1.0);
    assert_eq!(reading.condition_sum, 6.0);
    assert_eq!(reading.forward_error_bound, 6e-16);
    assert_eq!(reading.reverse_error_bound, 6e-16);
}

#[test]
fn declared_reverse_factor_drives_the_bound() {
    let reading = evaluate_aderr(&request(json!({
        "op_conditions": [1.0, 2.0, 3.0], "u": 1e-16, "n_ops": 3,
        "reverse_factor": 0.5
    })))
    .unwrap();
    assert_eq!(reading.reverse_factor, 0.5);
    assert_eq!(reading.reverse_error_bound, 3e-16);
    assert_eq!(reading.optimal_mode, "reverse");
}

#[test]
fn honest_boundaries_are_preserved() {
    // n_ops = 0 ⇒ undetermined。
    match evaluate_aderr(&request(json!({
        "op_conditions": [], "u": 1e-16, "n_ops": 0
    }))) {
        Err(AderrError::Undetermined(reason)) => assert!(reason.contains("n_ops_zero"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // u < 0 ⇒ undetermined。
    match evaluate_aderr(&request(json!({
        "op_conditions": [1.0], "u": -1e-16, "n_ops": 1
    }))) {
        Err(AderrError::Undetermined(reason)) => assert!(reason.contains("u_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 条件数非有限 ⇒ undetermined（直接构造，NaN 不能过 JSON）。
    let reading = AderrRequest {
        op_conditions: Some(vec![1.0, f64::NAN]),
        u: Some(1e-16),
        n_ops: Some(2),
        reverse_factor: None,
    };
    match evaluate_aderr(&reading) {
        Err(AderrError::Undetermined(reason)) => {
            assert!(reason.contains("condition_non_finite"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 条件数长度与 n_ops 不一致 ⇒ undetermined。
    match evaluate_aderr(&request(json!({
        "op_conditions": [1.0], "u": 1e-16, "n_ops": 2
    }))) {
        Err(AderrError::Undetermined(reason)) => {
            assert!(reason.contains("op_count_mismatch"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺字段 ⇒ missing。
    match evaluate_aderr(&request(json!({"u": 1e-16, "n_ops": 1}))) {
        Err(AderrError::Missing(reason)) => {
            assert!(reason.contains("op_conditions_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_aderr(&request(json!({"op_conditions": [1.0], "n_ops": 1}))) {
        Err(AderrError::Missing(reason)) => assert!(reason.contains("u_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_aderr(&request(json!({"op_conditions": [1.0], "u": 1e-16}))) {
        Err(AderrError::Missing(reason)) => assert!(reason.contains("n_ops_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
