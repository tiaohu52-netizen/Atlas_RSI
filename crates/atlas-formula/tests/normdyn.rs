//! K4 接入：归一化与残差流动力学公式（`formulas/normdyn.atlas`）是数据，
//! 由通用求值器执行，Rust 侧没有逐算子分支。
//!
//! 期望值全部手算闭式（Pre-Norm 方差递推 / 信噪比 / 尺度偏差界），不复用被测内核。
//! 不在公式语言里的部分（爆炸深度 ceil、Post-Norm 条件判定、A1–A4 假设合取）
//! 由 `atlas-normdyn` crate 承担，此处不冒充已登记。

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
fn pre_norm_variance_is_linear_recurrence() {
    // v_L = v0 + Σ c_l² f_l² = 1 + 4·(0.25·1) = 2
    let value = scalar(
        "norm_pre_norm_variance",
        &[
            Value::Scalar(1.0),
            Value::Vector(vec![0.5, 0.5, 0.5, 0.5]),
            Value::Vector(vec![1.0, 1.0, 1.0, 1.0]),
        ],
    );
    assert!((value - 2.0).abs() < 1e-12);
    assert_eq!(
        library()
            .return_unit(
                "norm_pre_norm_variance",
                &[
                    arg("variance", false),
                    arg("ratio", true),
                    arg("variance", true),
                ],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("variance")
    );
}

#[test]
fn snr_closed_forms() {
    assert!((scalar("norm_snr_pre", &[Value::Scalar(4.0), Value::Scalar(1.0), Value::Scalar(0.25)]) - 8.0).abs() < 1e-12);
    assert!((scalar("norm_snr_post", &[Value::Scalar(0.25)]) - 4.0).abs() < 1e-12);
    assert_eq!(
        library()
            .return_unit("norm_snr_post", &[arg("variance", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("variance^-1")
    );
}

#[test]
fn scale_deviation_bound_matches_closed_form() {
    // g=2, s²=1, ε=0 ⇒ |1 − sqrt(1/4)| = 0.5
    let value = scalar(
        "norm_scale_deviation_bound",
        &[Value::Scalar(2.0), Value::Scalar(1.0), Value::Scalar(0.0)],
    );
    assert!((value - 0.5).abs() < 1e-12);
    assert_eq!(
        library()
            .return_unit(
                "norm_scale_deviation_bound",
                &[
                    arg("ratio", false),
                    arg("variance", false),
                    arg("variance", false),
                ],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}
