//! K34 接入：混合时间公式（`formulas/mixing.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（精确混合时间、Dirichlet 型、域外分支）由 `atlas-mixing` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn mixing_laws_are_the_standard_results() {
    assert_eq!(scalar("mc_spectral_gap", &[Value::Scalar(0.5)]), 0.5);
    let bound = scalar(
        "mc_cheeger_bound",
        &[Value::Scalar(0.5), Value::Scalar(0.01)],
    );
    assert!((bound - 18.420680743952367).abs() < 1e-12, "{bound}");
    assert_eq!(scalar("mc_conductance_lower", &[Value::Scalar(0.5)]), 0.25);
}

#[test]
fn exact_mixing_time_is_not_registered() {
    assert!(library().eval("mc_exact_mixing_time", &[]).is_none());
}
