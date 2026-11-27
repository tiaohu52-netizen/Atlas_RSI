//! K8 接入：学习理论界公式（`formulas/learn.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（VC / Massart / 范数 Rademacher / PAC-Bayes / 稳定性 /
//! Fano / Le Cam / NFL / VC 维上界），不复用被测内核。
//! 不在公式语言里的部分（可算性分级、空泛标记、域外分支）由 `atlas-learning` 承担。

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
fn vc_bound_matches_closed_form() {
    let value = scalar(
        "learn_vc_bound",
        &[Value::Scalar(1000.0), Value::Scalar(50.0), Value::Scalar(0.05)],
    );
    let expect = ((8.0f64 / 1000.0)
        * (50.0 * ((2.0f64 * 1000.0 / 50.0).ln() + 1.0) + (4.0f64 / 0.05).ln()))
    .sqrt();
    assert!((value - expect).abs() < 1e-12);
}

#[test]
fn massart_and_norm_rademacher() {
    let massart = scalar(
        "learn_massart_rademacher_bound",
        &[Value::Scalar(100.0), Value::Scalar(2.0), Value::Scalar(250.0)],
    );
    // 两尾联合界形式：c·sqrt(2 ln(2N)/n)（K83 接入时修正，见公式注释）。
    assert!((massart - 2.0f64 * (2.0f64 * (2.0 * 100.0f64).ln() / 250.0).sqrt()).abs() < 1e-12);
    // 回归对照：N=2, n=2 的精确值 1.0 必须被界盖住。
    let small = scalar(
        "learn_massart_rademacher_bound",
        &[Value::Scalar(2.0), Value::Scalar(1.0), Value::Scalar(2.0)],
    );
    assert!(small >= 1.0, "N=2,n=2 的界 {small} 必须 ≥ 精确值 1.0");
    let norm = scalar(
        "learn_norm_rademacher_bound",
        &[Value::Scalar(1.0), Value::Scalar(4.0), Value::Scalar(100.0)],
    );
    assert!((norm - 0.4).abs() < 1e-12);
    // x_max 带元素单位，界带同一单位
    assert_eq!(
        library()
            .return_unit(
                "learn_norm_rademacher_bound",
                &[
                    arg("ratio", false),
                    arg("variance", false),
                    arg("scalar", false),
                ],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("variance")
    );
}

#[test]
fn kl_gaussian_same_distribution_is_zero() {
    let kl = scalar(
        "learn_kl_gaussian",
        &[
            Value::Scalar(0.5),
            Value::Scalar(2.0),
            Value::Scalar(0.5),
            Value::Scalar(2.0),
        ],
    );
    assert!(kl.abs() < 1e-12);
}

/// 非零 KL 的多点独立手算对照：同分布时 log 项恰为 0，旧 oracle 因此掩盖了因子 2。
#[test]
fn kl_gaussian_nonzero_matches_hand_computed_divergence() {
    // Q=N(0,1)、P=N(1,2)：KL = (1+1)/4 − 1/2 + 0.5·ln2 = 0.34657359027997264。
    let first = scalar(
        "learn_kl_gaussian",
        &[
            Value::Scalar(0.0),
            Value::Scalar(1.0),
            Value::Scalar(1.0),
            Value::Scalar(2.0),
        ],
    );
    let expect_first = 0.5 * 2.0f64.ln();
    assert!((first - expect_first).abs() < 1e-12, "KL={first}");

    // Q=N(2,0.5)、P=N(0,3)：KL = 4.5/6 − 1/2 + 0.5·ln6 = 1.1458797346140275。
    let second = scalar(
        "learn_kl_gaussian",
        &[
            Value::Scalar(2.0),
            Value::Scalar(0.5),
            Value::Scalar(0.0),
            Value::Scalar(3.0),
        ],
    );
    let expect_second = 4.5 / 6.0 - 0.5 + 0.5 * 6.0f64.ln();
    assert!((second - expect_second).abs() < 1e-12, "KL={second}");
}

#[test]
fn pac_bayes_and_stability() {
    let pac = scalar(
        "learn_pac_bayes_bound",
        &[Value::Scalar(1000.0), Value::Scalar(2.0), Value::Scalar(0.05)],
    );
    let expect = ((2.0f64 + (2.0f64 * 1000.0 / 0.05).ln()) / (2.0f64 * 1000.0)).sqrt();
    assert!((pac - expect).abs() < 1e-12);

    let beta = scalar(
        "learn_stability_beta",
        &[Value::Scalar(2.0), Value::Scalar(0.5), Value::Scalar(100.0)],
    );
    assert!((beta - 0.08).abs() < 1e-12);

    let bound = scalar(
        "learn_stability_bound",
        &[
            Value::Scalar(2.0),
            Value::Scalar(0.5),
            Value::Scalar(100.0),
            Value::Scalar(1.0),
            Value::Scalar(0.05),
        ],
    );
    let expect = 2.0f64 * 0.08 + (4.0f64 * 100.0 * 0.08 + 1.0) * ((1.0f64 / 0.05).ln() / 200.0).sqrt();
    assert!((bound - expect).abs() < 1e-12);
}

#[test]
fn fano_le_cam_and_nfl() {
    let fano = scalar(
        "learn_fano_lower_bound",
        &[Value::Scalar(2.0), Value::Scalar(0.0)],
    );
    assert!(fano < 0.0);
    assert!((fano - (1.0f64 - 1.0 / 2.0f64.ln())).abs() < 1e-12);

    let le_cam = scalar("learn_le_cam_lower_bound", &[Value::Scalar(0.2)]);
    assert!((le_cam - 0.4).abs() < 1e-12);

    assert_eq!(scalar("learn_nfl_average_error", &[]), 0.5);
}

#[test]
fn vc_dimension_upper_bound_and_gap() {
    let wl = 12000.0f64;
    let value = scalar(
        "learn_vc_dimension_upper_bound",
        &[Value::Scalar(1000.0), Value::Scalar(12.0), Value::Scalar(1.0)],
    );
    assert!((value - wl * wl.ln()).abs() < 1e-9);

    assert_eq!(
        scalar(
            "learn_generalization_gap",
            &[Value::Scalar(0.5), Value::Scalar(0.3)]
        ),
        0.2
    );
}
