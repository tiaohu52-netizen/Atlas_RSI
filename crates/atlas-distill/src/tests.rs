//! K78 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::distill::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

fn request(teacher: f64, student: f64, temperature: Option<f64>, n: u32) -> DistillRequest {
    serde_json::from_value(json!({
        "n": n, "teacher_error": teacher, "student_error": student,
        "temperature": temperature
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_distill(&request(0.1, 0.2, Some(2.0), 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["total_error"].as_str(), Some("distill_error"));
    assert_eq!(bindings["temperature_scaling"].as_str(), Some("distill_temperature_scaling"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("distill_error").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("distill_temperature_scaling").is_some(), "绑定的公式必须可解析");
    let err_formula = match lib.eval("distill_error", &[Value::Scalar(0.1), Value::Scalar(0.2)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("distill_error 应返回标量，得到 {other:?}"),
    };
    let temp_formula = match lib.eval("distill_temperature_scaling", &[Value::Scalar(2.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("distill_temperature_scaling 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.total_error, err_formula, "生产值必须来自公式求值器");
    assert_eq!(reading.temperature_scaling, Some(temp_formula), "生产值必须来自公式求值器");
}

#[test]
fn distill_matches_independent_oracle_across_inputs() {
    for (teacher, student, temp) in [(0.1, 0.2, 2.0), (0.0, 0.0, 1.0), (0.5, 0.25, 4.0), (1.0, 1.0, 0.5), (0.3, 0.7, 10.0)] {
        let reading = evaluate_distill(&request(teacher, student, Some(temp), 1)).unwrap();
        let error_oracle = teacher + student; // 独立手算分解，不取自被测实现
        let temp_oracle = 1.0 / temp; // 独立手算温度倒数
        approx(reading.total_error, error_oracle, 1e-12);
        approx(reading.temperature_scaling.unwrap(), temp_oracle, 1e-12);
        assert_eq!(reading.status, "ready");
    }
    // 缺温度 ⇒ 不报缩放（None），不是补 0。
    let reading = evaluate_distill(&request(0.1, 0.2, None, 1)).unwrap();
    assert_eq!(reading.temperature_scaling, None);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_distill(&request(-0.1, 0.2, Some(2.0), 1)).unwrap_err();
    assert!(matches!(err, DistillError::Undetermined(_)), "teacher<0 应 undetermined，得 {err:?}");
    let err = evaluate_distill(&request(0.1, -0.2, Some(2.0), 1)).unwrap_err();
    assert!(matches!(err, DistillError::Undetermined(_)), "student<0 应 undetermined，得 {err:?}");
    // 温度 ≤ 0 ⇒ undetermined（1/T 在 T=0 发散，不补 inf/0）。
    for bad_temp in [0.0, -1.0, -0.5] {
        let err = evaluate_distill(&request(0.1, 0.2, Some(bad_temp), 1)).unwrap_err();
        assert!(matches!(err, DistillError::Undetermined(_)), "T={bad_temp} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_distill(&request(0.1, 0.2, Some(2.0), 0)).unwrap_err();
    assert!(matches!(err, DistillError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调标量函数验有限性守卫。
    assert!(matches!(distill_error(f64::NAN, 0.2), Err(DistillError::Undetermined(_))));
    assert!(matches!(temperature_scaling(f64::NAN), Err(DistillError::Undetermined(_))));
    assert!(matches!(temperature_scaling(f64::INFINITY), Err(DistillError::Undetermined(_))));
    assert!(matches!(temperature_scaling(0.0), Err(DistillError::Undetermined(_))));
}
