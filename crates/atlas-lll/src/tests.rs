//! K22 接入测试：闭式参照全部手算（LLL 逼近界），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::lll::*;

#[test]
fn lll_bounds_match_hand_values() {
    // n=3：2^1 = 2；正交性缺陷 2^{3·2/4} = 2^1.5 = 2.8284271247461903。
    assert_eq!(approximation_factor_bound(3).unwrap(), 2.0);
    assert!(
        (orthogonality_defect_bound(3).unwrap() - 2.8284271247461903).abs() < 1e-15
    );
    match approximation_factor_bound(1) {
        Err(LllError::Undetermined(reason)) => {
            assert!(reason.contains("n_too_small"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn bkz_is_honestly_undetermined() {
    let reading =
        evaluate_lll(&serde_json::from_value(json!({"n": 5, "request_bkz": true})).unwrap())
            .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.unwrap().contains("bkz_heuristic_not_registered"));
    let reading = evaluate_lll(&serde_json::from_value(json!({"n": 5})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready");
}

fn request(n: u32) -> LllRequest {
    serde_json::from_value(json!({"n": n})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_lll(&request(5)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["approximation_factor_bound"].as_str(), Some("lll_approximation_factor"));
    assert_eq!(bindings["orthogonality_defect_bound"].as_str(), Some("lll_orthogonality_defect"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("lll_approximation_factor").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("lll_orthogonality_defect").is_some(), "绑定的公式必须可解析");
    let factor = match lib.eval("lll_approximation_factor", &[Value::Scalar(5.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("lll_approximation_factor 应返回标量，得到 {other:?}"),
    };
    let defect = match lib.eval("lll_orthogonality_defect", &[Value::Scalar(5.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("lll_orthogonality_defect 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.approximation_factor_bound, factor, "生产值必须来自公式求值器");
    assert_eq!(reading.orthogonality_defect_bound, defect, "生产值必须来自公式求值器");
}

#[test]
fn lll_bounds_match_independent_oracle_across_dimensions() {
    for n in [2u32, 3, 4, 5, 10] {
        let reading = evaluate_lll(&request(n)).unwrap();
        // 独立手算闭式真值：2^((n−1)/2) 与 2^(n(n−1)/4)，用 powf 走与生产 exp/log 不同的路径。
        let factor_oracle = 2.0f64.powf((n - 1) as f64 / 2.0);
        let defect_oracle = 2.0f64.powf(n as f64 * (n - 1) as f64 / 4.0);
        let rel = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
        assert!(rel(reading.approximation_factor_bound, factor_oracle), "n={n} factor");
        assert!(rel(reading.orthogonality_defect_bound, defect_oracle), "n={n} defect");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for n in [0u32, 1] {
        let err = evaluate_lll(&request(n)).unwrap_err();
        assert!(matches!(err, LllError::Undetermined(_)), "n={n} 应 undetermined，得 {err:?}");
    }
}
