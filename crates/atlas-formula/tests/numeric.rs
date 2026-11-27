//! K0 接入：浮点语义与归约可重现性公式（`formulas/numeric.atlas`）是数据，
//! 由通用求值器执行，Rust 侧没有逐算子分支。
//!
//! 期望值全部手算闭式（Higham 2002, Lemma 3.1 / 定理 2.1），不复用被测内核。
//! 不在公式语言里的部分（u=2^-p、pairwise/blocked/lane 深度、证书合取）
//! 由 `atlas-numeric` crate 承担，此处不冒充已登记。

use atlas_core::Unit;
use atlas_formula::{library, ArgType, Value};

fn arg(unit: &str, array: bool) -> ArgType {
    ArgType {
        unit: Unit::from_name(unit),
        array,
    }
}

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn gamma_matches_higham_closed_form() {
    let u = 2.0f64.powi(-24);
    let gamma = scalar("numeric_gamma", &[Value::Scalar(2.0), Value::Scalar(u)]);
    let expect = (2.0 * u) / (1.0 - 2.0 * u);
    assert!((gamma - expect).abs() < 1e-18);
    assert!((gamma - 1.19209304e-7).abs() < 1e-13);
    assert_eq!(
        library()
            .return_unit("numeric_gamma", &[arg("scalar", false), arg("scalar", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("scalar")
    );
}

#[test]
fn serial_depth_is_n_minus_one() {
    assert_eq!(
        scalar("numeric_depth_serial", &[Value::Scalar(16.0)]),
        15.0
    );
    assert_eq!(
        scalar("numeric_depth_serial", &[Value::Scalar(1.0)]),
        0.0
    );
}

#[test]
fn abs_bound_is_gamma_times_sum_abs() {
    let u = 2.0f64.powi(-24);
    let bound = scalar(
        "numeric_sum_abs_bound",
        &[
            Value::Scalar(15.0),
            Value::Scalar(u),
            Value::Scalar(100.0),
        ],
    );
    let gamma = (15.0 * u) / (1.0 - 15.0 * u);
    assert!((bound - gamma * 100.0).abs() < 1e-12);
    // 界带元素单位（这里是 variance）
    assert_eq!(
        library()
            .return_unit(
                "numeric_sum_abs_bound",
                &[
                    arg("scalar", false),
                    arg("scalar", false),
                    arg("variance", false),
                ],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("variance")
    );
}

#[test]
fn condition_number_is_ratio_of_sums() {
    let kappa = scalar(
        "numeric_sum_condition",
        &[Value::Scalar(33554433.0), Value::Scalar(1.0)],
    );
    assert_eq!(kappa, 33554433.0);
    assert_eq!(
        library()
            .return_unit("numeric_sum_condition", &[arg("variance", false), arg("variance", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}

#[test]
fn bad_bound_combines_two_gammas() {
    let u = 2.0f64.powi(-24);
    let bad = scalar(
        "numeric_bad_bound",
        &[
            Value::Scalar(2.0),
            Value::Scalar(2.0),
            Value::Scalar(u),
            Value::Scalar(33554433.0),
        ],
    );
    let gamma = (2.0 * u) / (1.0 - 2.0 * u);
    let expect = (gamma + gamma) * 33554433.0;
    assert!((bad - expect).abs() < 1e-6);
    assert!(bad > 8.0 && bad < 8.000002);
}
