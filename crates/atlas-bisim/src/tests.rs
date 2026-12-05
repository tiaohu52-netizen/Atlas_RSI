//! K58 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::bisim::*;

fn request(states: u32, transitions: u32, n: u32) -> BisimRequest {
    serde_json::from_value(json!({
        "n": n, "states": states, "transitions": transitions
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_bisim(&request(16, 8, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["refinement_complexity"].as_str(), Some("bisim_refinement"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("bisim_refinement").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("bisim_refinement", &[Value::Scalar(8.0), Value::Scalar(16.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("bisim_refinement 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.refinement_complexity, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn refinement_matches_independent_oracle_across_points() {
    // 独立手算：ln 2 = 0.6931471805599453094172321214581765680755…，
    // ln(2^k) = k·ln 2，m·log n 逐点手算，不取自被测实现。
    const LN2: f64 = 0.693_147_180_559_945_309_4;
    for (states, transitions, oracle) in [
        (1u32, 5u32, 0.0),          // 5·ln 1 = 0
        (2, 3, 3.0 * LN2),          // 3·ln 2
        (4, 2, 4.0 * LN2),          // 2·ln 4 = 2·2·ln 2
        (8, 1, 3.0 * LN2),          // 1·ln 8 = 3·ln 2
        (16, 8, 32.0 * LN2),        // 8·ln 16 = 8·4·ln 2
        (32, 4, 20.0 * LN2),        // 4·ln 32 = 4·5·ln 2
    ] {
        let reading = evaluate_bisim(&request(states, transitions, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let got = reading.refinement_complexity;
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "states={states} transitions={transitions}: got {got}, 手算 oracle {oracle}"
        );
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_bisim(&request(16, 8, 0)).unwrap_err();
    assert!(matches!(err, BisimError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // states=0 ⇒ log 0 无定义：求值器如实拒绝，不得回退手写值或补 0。
    let err = evaluate_bisim(&request(0, 8, 1)).unwrap_err();
    assert!(matches!(err, BisimError::Undetermined(_)), "states=0 应 undetermined，得 {err:?}");
    assert!(matches!(refinement_complexity(0, 8), Err(BisimError::Undetermined(_))));
}
