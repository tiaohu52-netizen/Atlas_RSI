//! K42 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::approxratio::*;

fn request(approx: f64, opt: f64, n: u32) -> ApproxRatioRequest {
    serde_json::from_value(json!({
        "n": n, "approx": approx, "opt": opt
    }))
    .unwrap()
}

fn request_with_gap(approx: f64, opt: f64, ip_opt: f64, lp_opt: f64, n: u32) -> ApproxRatioRequest {
    serde_json::from_value(json!({
        "n": n, "approx": approx, "opt": opt, "ip_opt": ip_opt, "lp_opt": lp_opt
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_approxratio(&request_with_gap(3.0, 2.0, 2.0, 1.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["ratio"].as_str(), Some("approxratio_ratio"));
    assert_eq!(bindings["integrality_gap"].as_str(), Some("approxratio_integrality_gap"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("approxratio_ratio").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("approxratio_integrality_gap").is_some(), "绑定的公式必须可解析");
    let formula_ratio = match lib.eval("approxratio_ratio", &[Value::Scalar(3.0), Value::Scalar(2.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("approxratio_ratio 应返回标量，得到 {other:?}"),
    };
    let formula_gap = match lib.eval("approxratio_integrality_gap", &[Value::Scalar(2.0), Value::Scalar(1.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("approxratio_integrality_gap 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.ratio, formula_ratio, "生产值必须来自公式求值器");
    assert_eq!(reading.integrality_gap, Some(formula_gap), "生产值必须来自公式求值器");
}

#[test]
fn ratio_and_gap_match_independent_oracle_across_points() {
    // 独立手算闭式：ratio = approx/opt，gap = ip_opt/lp_opt；期望值逐点手算，不取自被测实现。
    // 3/2 = 1.5；10/4 = 2.5；1/8 = 0.125；7/7 = 1。
    for (approx, opt, oracle_ratio) in [(3.0f64, 2.0f64, 1.5f64), (10.0, 4.0, 2.5), (1.0, 8.0, 0.125), (7.0, 7.0, 1.0)] {
        let reading = evaluate_approxratio(&request(approx, opt, 1)).unwrap();
        assert_eq!(reading.ratio, oracle_ratio, "approx={approx}, opt={opt}");
        assert_eq!(reading.integrality_gap, None, "未给 ip_opt/lp_opt 时不报积分间隙");
        assert_eq!(reading.status, "ready");
    }
    // 2/1 = 2；5/4 = 1.25；9/3 = 3；7/2 = 3.5。
    for (ip_opt, lp_opt, oracle_gap) in [(2.0f64, 1.0f64, 2.0f64), (5.0, 4.0, 1.25), (9.0, 3.0, 3.0), (7.0, 2.0, 3.5)] {
        let reading = evaluate_approxratio(&request_with_gap(3.0, 2.0, ip_opt, lp_opt, 1)).unwrap();
        assert_eq!(reading.integrality_gap, Some(oracle_gap), "ip_opt={ip_opt}, lp_opt={lp_opt}");
        assert_eq!(reading.ratio, 1.5);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_approxratio(&request(1.0, 0.0, 1)).unwrap_err();
    assert!(matches!(err, ApproxRatioError::Undetermined(_)), "opt=0 应 undetermined，得 {err:?}");
    let err = evaluate_approxratio(&request_with_gap(3.0, 2.0, 2.0, 0.0, 1)).unwrap_err();
    assert!(matches!(err, ApproxRatioError::Undetermined(_)), "lp_opt=0 应 undetermined，得 {err:?}");
    let err = evaluate_approxratio(&request(3.0, 2.0, 0)).unwrap_err();
    assert!(matches!(err, ApproxRatioError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // 非有限值无法经 JSON 抵达（serde_json 映成 null）；直接构造请求/调函数验有限性守卫。
    let inf = ApproxRatioRequest { n: 1, approx: f64::INFINITY, opt: 2.0, ip_opt: None, lp_opt: None };
    assert!(matches!(evaluate_approxratio(&inf), Err(ApproxRatioError::Undetermined(_))));
    assert!(matches!(approximation_ratio(f64::NAN, 2.0), Err(ApproxRatioError::Undetermined(_))));
    assert!(matches!(approximation_ratio(3.0, f64::NAN), Err(ApproxRatioError::Undetermined(_))));
    assert!(matches!(integrality_gap(f64::NAN, 1.0), Err(ApproxRatioError::Undetermined(_))));
    assert!(matches!(integrality_gap(2.0, f64::NAN), Err(ApproxRatioError::Undetermined(_))));
}
