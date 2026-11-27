//! K14 接入：矩阵乘法复杂度公式（`formulas/mmcomplex.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（ω 上界为发表数据、精确误差常数、域外分支）由 `atlas-mmcomplex`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn complexity_orders_are_the_published_laws() {
    assert!((scalar("mm_classical_flops", &[Value::Scalar(2.0)]) - 16.0).abs() < 1e-15);
    assert!((scalar("mm_strassen_order", &[Value::Scalar(2.0)]) - 7.0).abs() < 1e-12);
    assert!((scalar("mm_strassen_exponent", &[]) - 2.807354922057604).abs() < 1e-15);
    assert!((scalar("mm_strassen_error_factor", &[Value::Scalar(8.0)]) - 8.0).abs() < 1e-15);
}

#[test]
fn omega_bound_is_not_a_formula() {
    assert!(library().eval("mm_omega_bound", &[]).is_none());
}
