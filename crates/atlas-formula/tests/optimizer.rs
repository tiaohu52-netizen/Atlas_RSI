//! K7 接入：优化器动力学公式（`formulas/optimizer.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（Polyak / Lessard–Recht–Packard / Adam 增益），不复用被测内核。
//! 不在公式语言里的部分（Jury 表、单模谱半径分支、域外分支）由 `atlas-optimizer` 承担。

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
fn gd_rate_and_optimal() {
    // λ=0.5, η=0.5 ⇒ |1 − 0.25| = 0.75
    let rate = scalar(
        "opt_gd_rate",
        &[Value::Scalar(0.5), Value::Scalar(0.5)],
    );
    assert!((rate - 0.75).abs() < 1e-12);
    // μ=0.5, L=2 ⇒ (L−μ)/(L+μ) = 0.6
    let optimal_rate = scalar(
        "opt_gd_optimal_rate",
        &[Value::Scalar(0.5), Value::Scalar(2.0)],
    );
    assert!((optimal_rate - 0.6).abs() < 1e-12);
    let optimal_eta = scalar(
        "opt_gd_optimal_eta",
        &[Value::Scalar(0.5), Value::Scalar(2.0)],
    );
    assert!((optimal_eta - 0.8).abs() < 1e-12);
}

#[test]
fn hb_critical_boundaries() {
    let lower = scalar("opt_hb_critical_lower", &[Value::Scalar(0.25)]);
    assert!((lower - 0.25).abs() < 1e-12);
    let upper = scalar("opt_hb_critical_upper", &[Value::Scalar(0.25)]);
    assert!((upper - 2.25).abs() < 1e-12);
    let ceiling = scalar("opt_hb_critical_ceiling", &[Value::Scalar(0.25)]);
    assert!((ceiling - 2.5).abs() < 1e-12);
    // Polyak 最优率：κ=4 ⇒ (√4−1)/(√4+1) = 1/3
    let rho = scalar(
        "opt_hb_optimal_rate",
        &[Value::Scalar(0.5), Value::Scalar(2.0)],
    );
    assert!((rho - 1.0 / 3.0).abs() < 1e-12);
    let beta = scalar(
        "opt_hb_optimal_beta",
        &[Value::Scalar(0.5), Value::Scalar(2.0)],
    );
    assert!((beta - 1.0 / 9.0).abs() < 1e-12);
}

#[test]
fn adam_gain_noise_ball_and_sgd() {
    let gain = scalar(
        "opt_adam_effective_gain",
        &[
            Value::Scalar(2.0),
            Value::Scalar(0.5),
            Value::Scalar(0.1),
            Value::Scalar(1e-8),
        ],
    );
    assert!((gain - 0.1 * 2.0 / (2.0 * 0.5 + 1e-8)).abs() < 1e-12);

    let ball = scalar(
        "opt_adam_noise_ball",
        &[Value::Scalar(0.1), Value::Scalar(2.0), Value::Scalar(1e-8)],
    );
    assert!((ball - (0.1 * 2.0 - 2e-8) / 4.0).abs() < 1e-12);

    let rms = scalar(
        "opt_sgd_stationary_rms",
        &[Value::Scalar(1.0), Value::Scalar(0.5), Value::Scalar(0.1)],
    );
    assert!((rms - 0.1f64 * (0.5f64 / (1.0 * 1.5)).sqrt()).abs() < 1e-12);
}

#[test]
fn unit_identities() {
    let lib = library();
    // opt_gd_rate 的 η 带 1/u：λ=variance 时 η 的单位是 variance^-1
    assert_eq!(
        lib.return_unit(
            "opt_gd_rate",
            &[arg("variance", false), arg("variance^-1", false)],
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("ratio")
    );
    // opt_gd_optimal_eta 的返回带 1/u
    assert_eq!(
        lib.return_unit(
            "opt_gd_optimal_eta",
            &[arg("variance", false), arg("variance", false)],
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("variance^-1")
    );
}
