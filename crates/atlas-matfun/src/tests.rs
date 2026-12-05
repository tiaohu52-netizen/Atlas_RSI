//! K17 接入测试：闭式参照全部手算（exp 范数界、条件数、Newton 收敛域），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::matfun::*;

#[test]
fn exp_bound_and_condition_match_hand_values() {
    // exp(2) = 7.38905609893065。
    assert!((exp_norm_bound(2.0).unwrap() - 7.38905609893065).abs() < 1e-12);
    // κ = 3·2/6 = 1。
    assert!((condition_number(3.0, 2.0, 6.0).unwrap() - 1.0).abs() < 1e-15);
    match condition_number(3.0, 2.0, 0.0) {
        Err(MatFunError::Undetermined(reason)) => {
            assert!(reason.contains("f_norm_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn sign_newton_domain_is_honest() {
    // 全部远离虚轴 ⇒ 收敛。
    let (converges, distance) = sign_newton_converges(&[1.0, -2.0]).unwrap();
    assert!(converges);
    assert!((distance - 1.0).abs() < 1e-15);
    // 有虚轴特征值 ⇒ 不收敛。
    let (converges, distance) = sign_newton_converges(&[0.0, 2.0]).unwrap();
    assert!(!converges);
    assert!(distance.abs() < 1e-15);
    // 未声明谱 ⇒ undetermined。
    match sign_newton_converges(&[]) {
        Err(MatFunError::Undetermined(reason)) => {
            assert!(reason.contains("sign_needs_spectrum"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_matfun(
        &serde_json::from_value(json!({"a_norm": 2.0, "l_norm": 3.0, "f_norm": 6.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.exp_norm_bound - 7.38905609893065).abs() < 1e-12);
    assert!((reading.condition_number.unwrap() - 1.0).abs() < 1e-15);

    // 虚轴特征值 ⇒ undetermined。
    let reading = evaluate_matfun(
        &serde_json::from_value(json!({"a_norm": 2.0, "eigenvalue_real_parts": [0.0, 1.0]})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.sign_newton_converges, Some(false));

    // 非负范数非法。
    match evaluate_matfun(&serde_json::from_value(json!({"a_norm": -1.0})).unwrap()) {
        Err(MatFunError::Undetermined(reason)) => {
            assert!(reason.contains("a_norm_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_matfun(
        &serde_json::from_value(json!({"a_norm": 2.0, "l_norm": 3.0, "f_norm": 6.0})).unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["exp_norm_bound"].as_str(), Some("matfun_exp_norm_bound"));
    assert_eq!(bindings["condition_number"].as_str(), Some("matfun_condition_number"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["matfun_exp_norm_bound", "matfun_condition_number"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_bound = match lib.eval("matfun_exp_norm_bound", &[Value::Scalar(2.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("matfun_exp_norm_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.exp_norm_bound, formula_bound, "生产值必须来自公式求值器");
    let formula_cond = match lib
        .eval("matfun_condition_number", &[Value::Scalar(3.0), Value::Scalar(2.0), Value::Scalar(6.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("matfun_condition_number 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.condition_number, Some(formula_cond));
}

#[test]
fn matfun_laws_match_independent_oracle_across_norms() {
    // 手算闭式真值：exp(0)=1、exp(1)=e；κ = l·a/f，不取自被测实现。
    assert_eq!(exp_norm_bound(0.0).unwrap(), 1.0);
    assert!((exp_norm_bound(1.0).unwrap() - 2.718281828459045).abs() < 1e-12);
    assert_eq!(condition_number(4.0, 3.0, 2.0).unwrap(), 6.0);
    assert_eq!(condition_number(1.0, 2.0, 4.0).unwrap(), 0.5);
    let reading = evaluate_matfun(
        &serde_json::from_value(json!({"a_norm": 0.0, "l_norm": 4.0, "f_norm": 2.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.exp_norm_bound, 1.0);
    assert_eq!(reading.condition_number, Some(0.0));
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调纯函数验有限性守卫。
    assert!(matches!(exp_norm_bound(-1.0), Err(MatFunError::Undetermined(_))));
    assert!(matches!(exp_norm_bound(f64::NAN), Err(MatFunError::Undetermined(_))));
    assert!(matches!(exp_norm_bound(f64::INFINITY), Err(MatFunError::Undetermined(_))));
    assert!(matches!(condition_number(-1.0, 2.0, 6.0), Err(MatFunError::Undetermined(_))));
    assert!(matches!(condition_number(3.0, 2.0, 0.0), Err(MatFunError::Undetermined(_))));
    assert!(matches!(condition_number(3.0, 2.0, f64::NAN), Err(MatFunError::Undetermined(_))));
    // exp 上溢 ⇒ 公式求值失败 ⇒ undetermined，不兜底。
    assert!(matches!(exp_norm_bound(1.0e308), Err(MatFunError::Undetermined(_))));
}
