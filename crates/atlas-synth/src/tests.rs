//! K65 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::synth::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(bits: u32, n: u32) -> SynthRequest {
    serde_json::from_value(json!({"n": n, "bits": bits})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_synth(&request(4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["search_space"].as_str(), Some("synth_search_space"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("synth_search_space").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("synth_search_space", &[Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("synth_search_space 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.search_space, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn search_space_matches_independent_oracle() {
    for bits in [1u32, 2, 4, 8, 10] {
        let reading = evaluate_synth(&request(bits, 1)).unwrap();
        // 独立手算闭式真值 2^bits（精确整数幂），不取自被测实现的 exp(·log2) 口径。
        let oracle = 2.0f64.powi(bits as i32);
        approx(reading.search_space, oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
}

/// `constructively_correct` 是常量声明回显，不是标量闭式量：本轮原样保留。
#[test]
fn constructive_correctness_stays_a_declared_constant() {
    let reading = evaluate_synth(&request(4, 1)).unwrap();
    assert_eq!(reading.constructively_correct, "by_construction");
    assert!(
        reading.provenance["formula_bindings"]
            .get("constructively_correct")
            .is_none(),
        "声明回显不得冒充公式绑定"
    );
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_synth(&request(4, 0)).unwrap_err();
    assert!(matches!(err, SynthError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}
