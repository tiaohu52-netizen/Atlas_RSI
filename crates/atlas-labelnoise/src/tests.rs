//! K96 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::labelnoise::*;

fn request(eta: f64, risk: f64, n: u32) -> LabelNoiseRequest {
    serde_json::from_value(json!({
        "n": n, "eta": eta, "risk": risk
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_labelnoise(&request(0.1, 0.2, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["noisy_risk"].as_str(), Some("labelnoise_risk"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("labelnoise_risk").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("labelnoise_risk", &[Value::Scalar(0.1), Value::Scalar(0.2)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("labelnoise_risk 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.noisy_risk, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn noisy_risk_matches_independent_oracle_across_points() {
    // 独立手算：R_η = (1−η)R + η(1−R)，逐点先算两个乘积再相加（全取二进制可精确表示的点）。
    for (eta, risk, oracle, correctable) in [
        (0.0f64, 0.25f64, 0.25, true),      // 1·0.25 + 0·0.75
        (1.0, 0.25, 0.75, false),           // 0·0.25 + 1·0.75
        (0.5, 0.25, 0.5, false),            // 0.5·0.25 + 0.5·0.75 = 0.125+0.375
        (0.25, 0.5, 0.5, true),             // 0.75·0.5 + 0.25·0.5 = 0.375+0.125
        (0.25, 0.125, 0.3125, true),        // 0.09375 + 0.21875
        (0.125, 0.75, 0.6875, true),        // 0.65625 + 0.03125
        (0.375, 0.625, 0.53125, true),      // 0.390625 + 0.140625
    ] {
        let reading = evaluate_labelnoise(&request(eta, risk, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.noisy_risk, oracle, "eta={eta} risk={risk}");
        assert_eq!(reading.correctable, correctable, "eta={eta}");
    }
    // 十进制点：手算 R_η = R + η − 2ηR = 0.2 + 0.1 − 0.04 = 0.26。
    let reading = evaluate_labelnoise(&request(0.1, 0.2, 1)).unwrap();
    assert!((reading.noisy_risk - 0.26).abs() <= 1e-12, "got {}", reading.noisy_risk);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for (eta, risk) in [(1.5, 0.2), (-0.1, 0.2), (0.1, 1.2), (0.1, -0.2)] {
        let err = evaluate_labelnoise(&request(eta, risk, 1)).unwrap_err();
        assert!(matches!(err, LabelNoiseError::Undetermined(_)), "eta={eta} risk={risk} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_labelnoise(&request(0.1, 0.2, 0)).unwrap_err();
    assert!(matches!(err, LabelNoiseError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调函数验有限性守卫。
    assert!(matches!(noisy_risk(f64::NAN, 0.2), Err(LabelNoiseError::Undetermined(_))));
    assert!(matches!(noisy_risk(0.1, f64::INFINITY), Err(LabelNoiseError::Undetermined(_))));
}
