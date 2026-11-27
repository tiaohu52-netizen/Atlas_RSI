//! K21 接入：Nyström 公式（`formulas/nystrom.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（精确杠杆值、与精确核比较、域外分支）由 `atlas-nystrom` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn nystrom_bounds_are_the_drineas_mahoney_forms() {
    assert!(
        (scalar("nystrom_baseline_bound", &[Value::Scalar(5.0), Value::Scalar(100.0), Value::Scalar(10.0)]) - 55.0)
            .abs() < 1e-15
    );
    assert!(
        (scalar("nystrom_leverage_bound", &[Value::Scalar(5.0), Value::Scalar(2.0), Value::Scalar(100.0), Value::Scalar(10.0)]) - 75.0)
            .abs() < 1e-15
    );
    let rff = scalar("nystrom_rff_failure", &[Value::Scalar(100.0), Value::Scalar(0.1)]);
    assert!((rff - 2.0 * (-0.5f64).exp()).abs() < 1e-15);
}

#[test]
fn exact_kernel_comparison_is_not_registered() {
    assert!(library().eval("nystrom_exact_error", &[]).is_none());
}
