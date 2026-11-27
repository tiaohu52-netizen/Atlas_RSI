//! K39 接入测试：闭式参照全部手算（CG 收敛因子与 A-范数误差界），独立于被测实现。

use serde_json::json;

use crate::krylov::*;

fn request(body: serde_json::Value) -> KrylovRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn cg_bound_matches_hand_values() {
    // κ = 4 ⇒ √κ = 2 ⇒ factor = (2−1)/(2+1) = 1/3。
    assert!((cg_convergence_factor(4.0).unwrap() - 1.0 / 3.0).abs() < 1e-15);
    // k = 0 ⇒ 上界 = 2（定义）。
    assert_eq!(cg_error_bound(4.0, 0).unwrap(), 2.0);
    // k = 2 ⇒ 2·(1/3)² = 2/9。
    assert!((cg_error_bound(4.0, 2).unwrap() - 2.0 / 9.0).abs() < 1e-15);
    // κ = 100 ⇒ √κ = 10 ⇒ factor = 9/11；k = 1 ⇒ 18/11。
    assert!((cg_error_bound(100.0, 1).unwrap() - 18.0 / 11.0).abs() < 1e-15);
}

#[test]
fn gmres_is_honestly_undetermined() {
    match evaluate_krylov(&request(json!({"kappa": 4.0, "k": 2, "method": "gmres"}))) {
        Err(KrylovError::Undetermined(reason)) => {
            assert!(reason.contains("gmres_needs_spectrum"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn kappa_boundary_is_honest() {
    // κ = 1 ⇒ undetermined。
    match evaluate_krylov(&request(json!({"kappa": 1.0, "k": 2, "method": "cg"}))) {
        Err(KrylovError::Undetermined(reason)) => {
            assert!(reason.contains("kappa_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // κ < 1 ⇒ undetermined。
    match evaluate_krylov(&request(json!({"kappa": 0.5, "k": 2, "method": "cg"}))) {
        Err(KrylovError::Undetermined(reason)) => {
            assert!(reason.contains("kappa_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 未知方法 ⇒ undetermined。
    match evaluate_krylov(&request(json!({"kappa": 4.0, "k": 2, "method": "bicg"}))) {
        Err(KrylovError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_method"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_krylov(&request(json!({"kappa": 4.0, "k": 2, "method": "cg"}))).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.method, "cg");
    assert_eq!(reading.k, 2);
    assert!((reading.convergence_factor - 1.0 / 3.0).abs() < 1e-15);
    assert!((reading.error_bound - 2.0 / 9.0).abs() < 1e-15);

    // 缺字段 ⇒ missing。
    match evaluate_krylov(&request(json!({"k": 2, "method": "cg"}))) {
        Err(KrylovError::Missing(reason)) => assert!(reason.contains("kappa_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_krylov(&request(json!({"kappa": 4.0, "method": "cg"}))) {
        Err(KrylovError::Missing(reason)) => assert!(reason.contains("k_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    match evaluate_krylov(&request(json!({"kappa": 4.0, "k": 2}))) {
        Err(KrylovError::Missing(reason)) => assert!(reason.contains("method_missing"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
