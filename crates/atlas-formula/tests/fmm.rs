//! K30 接入：FMM 公式（`formulas/fmm.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（等价核界、多极展开推导、域外分支）由 `atlas-fmm` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn fmm_orders_are_the_standard_results() {
    assert_eq!(scalar("fmm_direct_flops", &[Value::Scalar(100.0)]), 10000.0);
    assert_eq!(scalar("fmm_flops", &[Value::Scalar(100.0)]), 100.0);
    assert_eq!(scalar("fmm_barnes_hut_error", &[Value::Scalar(0.5)]), 0.25);
}

#[test]
fn kernel_independent_bound_is_not_registered() {
    assert!(library().eval("fmm_kernel_independent_bound", &[]).is_none());
}
