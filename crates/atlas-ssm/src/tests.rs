//! K68 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::ssm::*;

fn request(d: u32, k: u32, dt: f64, n: u32) -> SsmRequest {
    serde_json::from_value(json!({"n": n, "d": d, "k": k, "dt": dt})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_ssm(&request(4, 8, 0.01, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["state_dim"].as_str(), Some("ssm_state_dim"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("ssm_state_dim").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("ssm_state_dim", &[Value::Scalar(4.0), Value::Scalar(8.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("ssm_state_dim 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.state_dim, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn state_dim_matches_independent_oracle() {
    for (d, k) in [(4u32, 8u32), (1, 1), (3, 5), (16, 4)] {
        let reading = evaluate_ssm(&request(d, k, 0.01, 1)).unwrap();
        // 独立手算闭式真值 d·k，不取自被测实现。
        let oracle = (d as f64) * (k as f64);
        assert_eq!(reading.state_dim, oracle, "d={d} k={k}");
        assert_eq!(reading.status, "ready");
    }
}

/// 锁定既有基线：`stable_discretization` 的判定是 `dt > 0`。
#[test]
fn stability_placeholder_baseline_is_unchanged() {
    assert!(evaluate_ssm(&request(4, 8, 0.01, 1)).unwrap().stable_discretization);
    assert!(!evaluate_ssm(&request(4, 8, 0.0, 1)).unwrap().stable_discretization);
    assert!(!evaluate_ssm(&request(4, 8, -0.01, 1)).unwrap().stable_discretization);
    let reading = evaluate_ssm(&request(4, 8, 0.01, 1)).unwrap();
    assert!(
        reading.provenance["formula_bindings"]
            .get("stable_discretization")
            .is_none(),
        "空壳判定不得冒充公式绑定"
    );
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_ssm(&request(4, 8, 0.01, 0)).unwrap_err();
    assert!(matches!(err, SsmError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}
