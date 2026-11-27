//! K15 接入：张量秩公式（`formulas/tensorrank.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（任意模数上界、精确秩 no-go、矩阵最优性失效）由
//! `atlas-tensorrank` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn cp_rank_bound_is_the_min_of_mode_products() {
    let bound = scalar(
        "tensor_cp_rank_upper_bound",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(4.0)],
    );
    assert!((bound - 6.0).abs() < 1e-15, "{bound}");
}

#[test]
fn exact_rank_is_not_registered() {
    for name in ["tensor_exact_cp_rank", "tensor_border_rank"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
