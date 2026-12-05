//! K92 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::csbound::*;

fn request(k: u32, mu: f64, n: u32) -> CsBoundRequest {
    serde_json::from_value(json!({
        "n": n, "k": k, "mu": mu
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_csbound(&request(1, 0.5, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["coherence_bound"].as_str(), Some("csbound_coherence"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("csbound_coherence").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("csbound_coherence", &[Value::Scalar(0.5)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("csbound_coherence 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.coherence_bound, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn coherence_bound_matches_independent_oracle_across_points() {
    // 独立手算 (1+1/μ)/2：先算倒数再取半和（全取二进制可精确表示的点），不取自被测实现。
    // recoverable 是 k < bound 的严格比较，逐点手算。
    for (mu, k, oracle, recoverable) in [
        (0.5f64, 1u32, 1.5f64, true),    // 1/0.5=2 ⇒ (1+2)/2=1.5；1<1.5
        (0.5, 2, 1.5, false),            // 2<1.5 不成立
        (1.0, 1, 1.0, false),            // (1+1)/2=1；1<1 不成立（严格）
        (0.25, 2, 2.5, true),            // 1/0.25=4 ⇒ 5/2=2.5；2<2.5
        (2.0, 1, 0.75, false),           // 1/2=0.5 ⇒ 1.5/2=0.75
        (0.125, 4, 4.5, true),           // 1/0.125=8 ⇒ 9/2=4.5；4<4.5
        (4.0, 1, 0.625, false),          // 1/4=0.25 ⇒ 1.25/2=0.625
    ] {
        let reading = evaluate_csbound(&request(k, mu, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.coherence_bound, oracle, "mu={mu}");
        assert_eq!(reading.recoverable, recoverable, "mu={mu} k={k}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0, -0.5] {
        let err = evaluate_csbound(&request(1, bad, 1)).unwrap_err();
        assert!(matches!(err, CsBoundError::Undetermined(_)), "mu={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_csbound(&request(1, 0.5, 0)).unwrap_err();
    assert!(matches!(err, CsBoundError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调函数验有限性守卫。
    assert!(matches!(coherence_bound(f64::NAN), Err(CsBoundError::Undetermined(_))));
    assert!(matches!(coherence_bound(f64::INFINITY), Err(CsBoundError::Undetermined(_))));
}
