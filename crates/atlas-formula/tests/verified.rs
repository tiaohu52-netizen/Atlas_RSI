//! K23 接入：验证 NLA 公式（`formulas/verified.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（Krawczyk 验证、区间条件数、域外分支）由 `atlas-verified`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn backward_error_is_rump_eta() {
    let eta = scalar(
        "verified_backward_error",
        &[
            Value::Scalar(0.5),
            Value::Scalar(2.0),
            Value::Scalar(3.0),
            Value::Scalar(4.0),
        ],
    );
    assert!((eta - 0.05).abs() < 1e-15, "{eta}");
}

#[test]
fn krawczyk_and_interval_condition_are_not_registered() {
    for name in ["verified_krawczyk", "verified_interval_condition"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
