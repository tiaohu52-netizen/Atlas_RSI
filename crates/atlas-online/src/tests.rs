//! K48 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::online::*;

fn request(t: u32, n_experts: u32, n: u32) -> OnlineRequest {
    serde_json::from_value(json!({
        "n": n, "t": t, "n_experts": n_experts
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_online(&request(16, 4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["hedge_bound"].as_str(), Some("online_hedge_bound"));
    assert_eq!(bindings["ftrl_bound"].as_str(), Some("online_ftrl_bound"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("online_hedge_bound").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("online_ftrl_bound").is_some(), "绑定的公式必须可解析");
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    let formula_hedge = scalar("online_hedge_bound", &[Value::Scalar(16.0), Value::Scalar(4.0)]);
    assert_eq!(reading.hedge_bound, formula_hedge, "生产值必须来自公式求值器");
    let formula_ftrl = scalar("online_ftrl_bound", &[Value::Scalar(16.0)]);
    assert_eq!(reading.ftrl_bound, formula_ftrl, "生产值必须来自公式求值器");
}

#[test]
fn bounds_match_independent_oracle_across_points() {
    // 独立手算：ln 2 = 0.6931471805599453094…，N = 2^k ⇒ log N = k·ln 2；
    // FTRL √T 取完全平方数逐点整数真值，不取自被测实现。
    const LN2: f64 = 0.693_147_180_559_945_309_4;
    for (t, n_experts, hedge_oracle) in [
        (0u32, 4u32, 0.0),                    // √(0·log 4) = 0
        (1, 2, LN2.sqrt()),                   // √(ln 2)
        (4, 2, 2.0 * LN2.sqrt()),             // √(4·ln 2) = 2√(ln 2)
        (9, 8, 3.0 * (3.0 * LN2).sqrt()),     // √(9·3·ln 2) = 3√(3 ln 2)
        (16, 4, 4.0 * (2.0 * LN2).sqrt()),    // √(16·2·ln 2) = 4√(2 ln 2)
    ] {
        let reading = evaluate_online(&request(t, n_experts, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let got = reading.hedge_bound;
        assert!(
            (got - hedge_oracle).abs() <= 1e-12 * hedge_oracle.abs().max(1.0),
            "t={t} n_experts={n_experts}: got {got}, 手算 oracle {hedge_oracle}"
        );
    }
    for (t, ftrl_oracle) in [(0u32, 0.0f64), (1, 1.0), (4, 2.0), (9, 3.0), (16, 4.0), (25, 5.0)] {
        let reading = evaluate_online(&request(t, 4, 1)).unwrap();
        assert_eq!(reading.ftrl_bound, ftrl_oracle, "t={t}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_experts in [0u32, 1] {
        let err = evaluate_online(&request(16, bad_experts, 1)).unwrap_err();
        assert!(matches!(err, OnlineError::Undetermined(_)), "n_experts={bad_experts} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_online(&request(16, 4, 0)).unwrap_err();
    assert!(matches!(err, OnlineError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
