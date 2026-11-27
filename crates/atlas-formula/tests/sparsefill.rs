//! K13 接入：稀疏填充公式（`formulas/sparsefill.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（维数分派、精确 fill 计数、域外分支）由 `atlas-sparsefill` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn grid_orders_are_the_nested_dissection_laws() {
    assert!((scalar("sparsefill_grid_fill_order", &[Value::Scalar(8.0)]) - 192.0).abs() < 1e-12);
    assert!((scalar("sparsefill_grid_flops_order", &[Value::Scalar(8.0)]) - 512.0).abs() < 1e-12);
    assert!(
        (scalar("sparsefill_grid_naive_flops_order", &[Value::Scalar(8.0)]) - 4096.0).abs()
            < 1e-12
    );
    assert!((scalar("sparsefill_elimination_height", &[Value::Scalar(8.0)]) - 3.0).abs() < 1e-12);
}

#[test]
fn exact_fill_counts_are_not_registered() {
    assert!(library().eval("sparsefill_exact_fill", &[]).is_none());
}
