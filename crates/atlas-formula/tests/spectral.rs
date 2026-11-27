//! K9 接入：解析谱参照公式（`formulas/spectral.atlas`）是数据，
//! 由通用求值器执行，Rust 侧没有逐算子分支。
//!
//! 期望值全部手算闭式（MP 支撑 / 原子 / 矩 / BBP），不复用被测内核。
//! 与观测谱公式（`spectrum` / `sorted_spectrum`）的划界：那些输入已观测矩阵，
//! 本文件输入维度声明；estimator 不同（`analytic_null_model` vs 实测）。

use std::f64::consts::PI;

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
fn mp_support_is_closed_form() {
    let a = scalar("spectral_mp_support_a", &[Value::Scalar(0.5), Value::Scalar(1.0)]);
    assert!((a - (1.0 - 0.5f64.sqrt()).powi(2)).abs() < 1e-12);
    let b = scalar("spectral_mp_support_b", &[Value::Scalar(2.0), Value::Scalar(1.0)]);
    assert!((b - (1.0 + 2.0f64.sqrt()).powi(2)).abs() < 1e-12);
    // 支撑单位是方差单位（u^2）。
    assert_eq!(
        library()
            .return_unit("spectral_mp_support_a", &[arg("ratio", false), arg("variance", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("variance")
    );
}

#[test]
fn rank_atom_is_zero_below_one() {
    assert!((scalar("spectral_rank_atom", &[Value::Scalar(2.0)]) - 0.5).abs() < 1e-12);
    assert_eq!(scalar("spectral_rank_atom", &[Value::Scalar(1.0)]), 0.0);
    assert_eq!(scalar("spectral_rank_atom", &[Value::Scalar(0.5)]), 0.0);
    assert_eq!(
        library()
            .return_unit("spectral_rank_atom", &[arg("ratio", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}

#[test]
fn mp_moments_match_closed_form() {
    // gamma=0.5, sigma2=1 ⇒ m1 = 1, m2 = 1.5
    assert_eq!(
        scalar("spectral_mp_moment1", &[Value::Scalar(0.5), Value::Scalar(1.0)]),
        1.0
    );
    assert!((scalar("spectral_mp_moment2", &[Value::Scalar(0.5), Value::Scalar(1.0)]) - 1.5).abs()
        < 1e-12);
    assert_eq!(
        library()
            .return_unit("spectral_mp_moment2", &[arg("ratio", false), arg("variance", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("variance^2")
    );
}

#[test]
fn bbp_limit_has_bulk_and_spike_branches() {
    // alpha <= 1+sqrt(gamma) ⇒ bulk 边缘
    let bulk = scalar("spectral_bbp_limit", &[Value::Scalar(1.2), Value::Scalar(0.5)]);
    assert!((bulk - (1.0 + 0.5f64.sqrt()).powi(2)).abs() < 1e-12);
    // alpha > 1+sqrt(gamma) ⇒ 孤点 alpha + gamma*alpha/(alpha-1)
    let spike = scalar("spectral_bbp_limit", &[Value::Scalar(3.0), Value::Scalar(0.5)]);
    assert!((spike - 3.75).abs() < 1e-12);
    assert_eq!(
        library()
            .return_unit("spectral_bbp_limit", &[arg("ratio", false), arg("ratio", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}

#[test]
fn mp_density_matches_closed_form_and_support() {
    // gamma=1, sigma2=1 ⇒ rho(1) = sqrt(3)/(2 pi)
    let density = scalar(
        "spectral_mp_density",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(1.0)],
    );
    assert!((density - 3.0f64.sqrt() / (2.0 * PI)).abs() < 1e-12);
    // 支撑外为 0
    assert_eq!(
        scalar(
            "spectral_mp_density",
            &[Value::Scalar(5.0), Value::Scalar(1.0), Value::Scalar(1.0)],
        ),
        0.0
    );
    // 密度单位是 1/方差单位。
    assert_eq!(
        library()
            .return_unit(
                "spectral_mp_density",
                &[arg("variance", false), arg("ratio", false), arg("variance", false)],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("variance^-1")
    );
}
