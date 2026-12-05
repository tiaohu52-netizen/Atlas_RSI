//! K77 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::sparseatt::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(n: u32, sparsity: u32) -> SparseAttRequest {
    serde_json::from_value(json!({"n": n, "sparsity": sparsity})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_sparseatt(&request(4, 2)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["pattern_count_bound"].as_str(),
        Some("sparseatt_patterns")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("sparseatt_patterns").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("sparseatt_patterns", &[Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("sparseatt_patterns 应返回标量，得到 {other:?}"),
    };
    assert_eq!(
        reading.pattern_count_bound, formula_value,
        "生产值必须来自公式求值器"
    );
}

#[test]
fn pattern_count_matches_independent_oracle() {
    for n in [1u32, 2, 4, 8, 10] {
        let reading = evaluate_sparseatt(&request(n, 1)).unwrap();
        // 独立手算闭式真值 2^n（精确整数幂），不取自被测实现的 exp(n·log2) 口径。
        let oracle = 2.0f64.powi(n as i32);
        approx(reading.pattern_count_bound, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_sparseatt(&request(0, 2)).unwrap_err();
    assert!(matches!(err, SparseAttError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}
