//! K84 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::regret::*;

fn request(t: u32, n_experts: u32, n: u32) -> RegretRequest {
    serde_json::from_value(json!({
        "n": n, "t": t, "n_experts": n_experts
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_regret(&request(16, 4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["regret_bound"].as_str(), Some("regret_leading"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("regret_leading").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("regret_leading", &[Value::Scalar(16.0), Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("regret_leading 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.regret_bound, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn regret_matches_independent_oracle_across_points() {
    // 独立手算：ln 2 = 0.6931471805599453094…，N = 2^k ⇒ log N = k·ln 2，
    // √(T·log N) 逐点代数化简，不取自被测实现。
    const LN2: f64 = 0.693_147_180_559_945_309_4;
    for (t, n_experts, oracle) in [
        (0u32, 4u32, 0.0),                    // √(0·log 4) = 0
        (1, 2, LN2.sqrt()),                   // √(ln 2)
        (4, 2, 2.0 * LN2.sqrt()),             // √(4·ln 2) = 2√(ln 2)
        (1, 4, (2.0 * LN2).sqrt()),           // √(2·ln 2)
        (9, 8, 3.0 * (3.0 * LN2).sqrt()),     // √(9·3·ln 2) = 3√(3 ln 2)
        (16, 4, 4.0 * (2.0 * LN2).sqrt()),    // √(16·2·ln 2) = 4√(2 ln 2)
    ] {
        let reading = evaluate_regret(&request(t, n_experts, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let got = reading.regret_bound;
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "t={t} n_experts={n_experts}: got {got}, 手算 oracle {oracle}"
        );
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_experts in [0u32, 1] {
        let err = evaluate_regret(&request(16, bad_experts, 1)).unwrap_err();
        assert!(matches!(err, RegretError::Undetermined(_)), "n_experts={bad_experts} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_regret(&request(16, 4, 0)).unwrap_err();
    assert!(matches!(err, RegretError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
