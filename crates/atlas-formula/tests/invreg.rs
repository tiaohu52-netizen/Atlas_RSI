//! K37 接入：反问题正则化公式（`formulas/invreg.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（最优截断点、L-curve、差异原则、谱计算、域外分支）由
//  `atlas-invreg` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn regularization_laws_are_the_standard_results() {
    assert!(
        (scalar("inv_tikhonov_bias", &[Value::Scalar(0.01), Value::Scalar(1.0)]) - 0.01).abs()
            < 1e-15
    );
    assert!(
        (scalar("inv_tikhonov_error", &[Value::Scalar(0.0001), Value::Scalar(0.001)]) - 0.0011)
            .abs() < 1e-15
    );
}

#[test]
fn optimal_parameter_selection_is_not_registered() {
    for name in ["inv_optimal_truncation", "inv_l_curve", "inv_discrepancy_principle"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
