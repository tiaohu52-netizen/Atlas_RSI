//! K95 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::mi::*;

fn request(x_bins: u32, y_bins: u32, samples: u32, n: u32) -> MiRequest {
    serde_json::from_value(json!({
        "n": n, "x_bins": x_bins, "y_bins": y_bins, "samples": samples
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_mi(&request(4, 5, 100, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["miller_madow_bias"].as_str(), Some("mi_miller_madow"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("mi_miller_madow").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("mi_miller_madow", &[Value::Scalar(4.0), Value::Scalar(5.0), Value::Scalar(100.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("mi_miller_madow 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.miller_madow_bias, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn bias_matches_independent_oracle_across_points() {
    // 独立手算：|X||Y|/n 用整数乘积再约分，逐点闭式真值，不取自被测实现。
    for (x_bins, y_bins, samples, oracle) in [
        (4u32, 5u32, 100u32, 0.2),      // 20/100 = 1/5
        (1, 1, 4, 0.25),                // 1/4
        (3, 7, 21, 1.0),                // 21/21 = 1
        (8, 9, 12, 6.0),                // 72/12 = 6
        (0, 5, 10, 0.0),                // 0/10 = 0
        (10, 10, 3, 100.0 / 3.0),       // 100/3
    ] {
        let reading = evaluate_mi(&request(x_bins, y_bins, samples, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.miller_madow_bias, oracle, "x={x_bins} y={y_bins} n={samples}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_mi(&request(4, 5, 0, 1)).unwrap_err();
    assert!(matches!(err, MiError::Undetermined(_)), "samples=0 应 undetermined，得 {err:?}");
    let err = evaluate_mi(&request(4, 5, 100, 0)).unwrap_err();
    assert!(matches!(err, MiError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
