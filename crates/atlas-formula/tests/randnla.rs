//! K12 接入：随机化 NLA 概率界公式（`formulas/randnla.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（尾部求和、HMT 合成、域外分支）由 `atlas-randnla` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn hmt_factor_is_the_oversampling_penalty() {
    // sqrt(1 + 2/(2−1)) = sqrt(3)。
    let factor = scalar("randnla_hmt_factor", &[Value::Scalar(2.0), Value::Scalar(2.0)]);
    assert!((factor - 3.0f64.sqrt()).abs() < 1e-15, "{factor}");
    // sqrt(1 + 2/5) = sqrt(1.4)。
    let factor = scalar("randnla_hmt_factor", &[Value::Scalar(2.0), Value::Scalar(6.0)]);
    assert!((factor - 1.4f64.sqrt()).abs() < 1e-15, "{factor}");
    // p → ∞ ⇒ 因子 → 1。
    let factor = scalar("randnla_hmt_factor", &[Value::Scalar(2.0), Value::Scalar(1.0e9)]);
    assert!((factor - 1.0).abs() < 1e-9, "{factor}");
}

#[test]
fn jl_failure_is_the_exponential_tail() {
    // 2·exp(−1·0.1²·100) = 2/e。
    let p = scalar(
        "randnla_jl_failure",
        &[Value::Scalar(0.1), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert!((p - 2.0 * (-1.0f64).exp()).abs() < 1e-15, "{p}");
    // m=2, ε=1, c=1 ⇒ 2·exp(−2) = 2/e²。
    let p = scalar(
        "randnla_jl_failure",
        &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(1.0)],
    );
    assert!((p - 2.0 * (-2.0f64).exp()).abs() < 1e-15, "{p}");
}

#[test]
fn power_iteration_factor_is_the_gap_power() {
    // (2/3)^{2·1} = 4/9。
    let factor = scalar(
        "randnla_power_iteration_factor",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(1.0)],
    );
    assert!((factor - 4.0 / 9.0).abs() < 1e-15, "{factor}");
    // q=0 ⇒ 1（无改进）。
    let factor = scalar(
        "randnla_power_iteration_factor",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(0.0)],
    );
    assert!((factor - 1.0).abs() < 1e-15, "{factor}");
    // q=2 ⇒ (2/3)^4 = 16/81。
    let factor = scalar(
        "randnla_power_iteration_factor",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(2.0)],
    );
    assert!((factor - 16.0 / 81.0).abs() < 1e-15, "{factor}");
}

#[test]
fn tail_sums_and_composition_are_not_registered() {
    for name in [
        "randnla_ey_tail_frobenius",
        "randnla_hmt_bound",
        "randnla_price_of_randomness",
    ] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
