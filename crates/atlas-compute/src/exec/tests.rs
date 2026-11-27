//! 公共执行切片测试：真值手算，失败分类逐类点名，原因码原文钉住（收敛不得改日志口径）。

use atlas_formula::Value;

use super::*;

fn scalar(value: f64) -> Value {
    Value::Scalar(value)
}

fn binding(port: &str, variable: &str, value: PortValue) -> PortBinding {
    PortBinding {
        port: port.to_string(),
        variable: variable.to_string(),
        value,
    }
}

#[test]
fn eval_scalar_agrees_with_a_hand_computed_oracle() {
    // 独立手算：1 − 0.2 = 0.8，不取自被测实现。
    let got = eval_scalar("actsparsity_rate", &[scalar(0.2)]).unwrap();
    assert_eq!(got, 0.8);
    let got = eval_scalar("parallel_work_span", &[scalar(10.0), scalar(2.0), scalar(4.0)]).unwrap();
    assert_eq!(got, 4.5); // 10/4 + 2
}

#[test]
fn unregistered_formula_is_invalid_input_not_a_fabricated_zero() {
    let error = eval_scalar("no_such_formula_registered", &[scalar(1.0)]).unwrap_err();
    assert_eq!(error.kind(), "invalid_input");
    assert_eq!(
        error.reason(),
        "formula_no_such_formula_registered_unregistered: 公式未登记"
    );
}

#[test]
fn wrong_arity_is_invalid_input() {
    let error = eval_scalar("actsparsity_rate", &[scalar(0.2), scalar(0.3)]).unwrap_err();
    assert_eq!(error.kind(), "invalid_input", "{error}");
    assert!(error.reason().starts_with("formula_actsparsity_rate_eval: "));
}

#[test]
fn out_of_domain_evaluation_is_undetermined() {
    // β=2 ⇒ 1/(2−β) 除零：数学不适用，不是「调用写错了」。
    let error = eval_scalar("learn_fast_rate_exponent", &[scalar(2.0)]).unwrap_err();
    assert_eq!(error.kind(), "undetermined", "{error}");
    assert!(error.reason().starts_with("formula_learn_fast_rate_exponent_eval: "));
}

#[test]
fn asking_a_vector_formula_for_a_scalar_is_invalid_input() {
    let error = eval_scalar(
        "moe_load_share",
        &[Value::Vector(vec![2.0, 2.0]), scalar(4.0)],
    )
    .unwrap_err();
    assert_eq!(error.kind(), "invalid_input");
    assert!(error.reason().starts_with("formula_moe_load_share_not_scalar: "));
}

#[test]
fn eval_vector_returns_rank_one_and_hand_values() {
    let got = eval_vector(
        "moe_load_share",
        &[Value::Vector(vec![2.0, 2.0]), scalar(4.0)],
    )
    .unwrap();
    assert_eq!(got, vec![0.5, 0.5]);
    let error = eval_vector("actsparsity_rate", &[scalar(0.2)]).unwrap_err();
    assert_eq!(error.kind(), "invalid_input");
    assert!(error.reason().starts_with("formula_actsparsity_rate_not_vector: "));
}

#[test]
fn scalar_entry_points_preserve_the_formula_librarys_non_finite_rejection() {
    // exp(1000·ln(1e10)) overflows. The formula library rejects it before scalar extraction.
    let args = [scalar(1e10), scalar(1000.0)];
    let raw_error = eval_scalar("fmm_truncation_factor", &args).unwrap_err();
    assert_eq!(raw_error.kind(), "undetermined");
    assert!(raw_error.reason().contains("不是有限数"));
    let error = eval_finite_scalar("fmm_truncation_factor", &args).unwrap_err();
    assert_eq!(error, raw_error);
    assert_eq!(eval_finite_scalar("actsparsity_rate", &[scalar(0.2)]).unwrap(), 0.8);
}

#[test]
fn bind_args_keeps_declared_order() {
    let bindings = vec![
        binding("work", "work", PortValue::Read(scalar(10.0))),
        binding("span", "span", PortValue::Read(scalar(2.0))),
        binding("processors", "p", PortValue::Read(scalar(4.0))),
    ];
    let args = bind_args(&bindings).unwrap();
    assert_eq!(args, vec![scalar(10.0), scalar(2.0), scalar(4.0)]);
}

#[test]
fn a_missing_port_is_missing_not_zero() {
    let bindings = vec![
        binding("work", "work", PortValue::Read(scalar(10.0))),
        binding("span", "span", PortValue::Missing),
    ];
    let error = bind_args(&bindings).unwrap_err();
    assert_eq!(error.kind(), "missing");
    assert_eq!(error.reason(), "port_span_missing: 端口 `span`（公式变量 `span`）缺值");
}

#[test]
fn a_backend_port_is_needs_backend() {
    let bindings = vec![binding(
        "spectrum",
        "sigma_max",
        PortValue::NeedsBackend("numpy.linalg.svd".to_string()),
    )];
    let error = bind_args(&bindings).unwrap_err();
    assert_eq!(error.kind(), "needs_backend");
    assert!(error.reason().contains("numpy.linalg.svd"));
    assert!(error.reason().starts_with("port_spectrum_needs_backend: "));
}

#[test]
fn empty_port_or_variable_names_are_refused() {
    for (port, variable) in [("", "p"), ("work", ""), ("  ", "p")] {
        let error = bind_args(&[binding(port, variable, PortValue::Read(scalar(1.0)))]).unwrap_err();
        assert_eq!(error.kind(), "invalid_input", "port={port:?} variable={variable:?}");
        assert!(error.reason().starts_with("port_binding_empty: "));
    }
}

#[test]
fn empty_bindings_evaluate_a_nullary_formula() {
    // Γ(3/2, ln 3) 是登记常数：零端口也必须能执行，不能被「缺值」误伤。
    let value = execute("learn_gamma_3_2_log3", &[]).unwrap();
    assert_eq!(value, scalar(0.471911628053264));
}

#[test]
fn execute_binds_then_evaluates_through_the_library() {
    let bindings = vec![
        binding("work", "work", PortValue::Read(scalar(10.0))),
        binding("span", "span", PortValue::Read(scalar(2.0))),
        binding("processors", "p", PortValue::Read(scalar(4.0))),
    ];
    assert_eq!(execute("parallel_work_span", &bindings).unwrap(), scalar(4.5));
    let mut broken = bindings;
    broken[2].value = PortValue::Missing;
    assert_eq!(execute("parallel_work_span", &broken).unwrap_err().kind(), "missing");
}

#[test]
fn the_five_reason_kinds_are_exactly_the_declared_vocabulary() {
    let cases = [
        (ExecFailure::InvalidInput("x".into()), "invalid_input"),
        (ExecFailure::Missing("x".into()), "missing"),
        (ExecFailure::NeedsBackend("x".into()), "needs_backend"),
        (ExecFailure::Undetermined("x".into()), "undetermined"),
        (ExecFailure::NumericalFailure("x".into()), "numerical_failure"),
    ];
    for (failure, kind) in cases {
        assert_eq!(failure.kind(), kind);
        assert_eq!(failure.reason(), "x");
        assert_eq!(failure.to_string(), format!("[{kind}] x"));
    }
}
