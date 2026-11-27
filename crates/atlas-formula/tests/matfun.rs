//! K17 接入：矩阵函数公式（`formulas/matfun.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（sign Newton 收敛域、scaling-and-squaring 常数、域外分支）由
//! `atlas-matfun` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn exp_bound_and_condition_are_the_standard_results() {
    assert!(
        (scalar("matfun_exp_norm_bound", &[Value::Scalar(2.0)]) - 7.38905609893065).abs()
            < 1e-12
    );
    assert!(
        (scalar(
            "matfun_condition_number",
            &[Value::Scalar(3.0), Value::Scalar(2.0), Value::Scalar(6.0)]
        ) - 1.0)
            .abs()
            < 1e-15
    );
}

#[test]
fn sign_newton_domain_is_not_registered() {
    assert!(library().eval("matfun_sign_newton_domain", &[]).is_none());
}
