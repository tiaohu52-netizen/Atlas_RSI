//! K59 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::symexec::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(branches: u32, n: u32) -> SymExecRequest {
    serde_json::from_value(json!({"n": n, "branches": branches})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_symexec(&request(4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["path_count_bound"].as_str(), Some("symexec_paths"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("symexec_paths").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("symexec_paths", &[Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("symexec_paths 应返回标量，得到 {other:?}"),
    };
    assert_eq!(
        reading.path_count_bound, formula_value,
        "生产值必须来自公式求值器"
    );
}

#[test]
fn path_count_matches_independent_oracle() {
    for branches in [1u32, 2, 4, 8, 10] {
        let reading = evaluate_symexec(&request(branches, 1)).unwrap();
        // 独立手算闭式真值 2^分支数（精确整数幂），不取自被测实现的 exp(·log2) 口径。
        let oracle = 2.0f64.powi(branches as i32);
        approx(reading.path_count_bound, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_symexec(&request(4, 0)).unwrap_err();
    assert!(matches!(err, SymExecError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}
