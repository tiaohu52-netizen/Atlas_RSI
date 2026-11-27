//! K29 接入：自动微分代价公式（`formulas/adcost.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（模式选择、逐算子求和、调度实现、域外分支）由 `atlas-adcost`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn reverse_bound_is_four_times_forward() {
    let bound = scalar("ad_reverse_flops_bound", &[Value::Scalar(6.0)]);
    assert!((bound - 24.0).abs() < 1e-15, "{bound}");
}

#[test]
fn full_jacobian_costs_are_the_mode_products() {
    let forward = scalar(
        "ad_full_jacobian_forward",
        &[Value::Scalar(2.0), Value::Scalar(6.0)],
    );
    assert!((forward - 12.0).abs() < 1e-15, "{forward}");
    let reverse = scalar(
        "ad_full_jacobian_reverse",
        &[Value::Scalar(1.0), Value::Scalar(6.0)],
    );
    assert!((reverse - 24.0).abs() < 1e-15, "{reverse}");
}

#[test]
fn checkpoint_memory_is_two_sqrt_n() {
    let memory = scalar("ad_checkpoint_memory", &[Value::Scalar(16.0)]);
    assert!((memory - 8.0).abs() < 1e-15, "{memory}");
    let memory = scalar("ad_checkpoint_memory", &[Value::Scalar(100.0)]);
    assert!((memory - 20.0).abs() < 1e-15, "{memory}");
}

#[test]
fn mode_selection_and_schedule_are_not_registered() {
    for name in ["ad_optimal_mode", "ad_checkpoint_schedule"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
