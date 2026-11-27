//! K28 接入：UQ 公式（`formulas/uq.atlas`）是数据，由通用求值器执行。
//!
//! 期望值取自 K28 demo 的闭式对照表，不复用被测内核。
//! 不在公式语言里的部分（张量求积、multi-index 枚举、支持集分组、Saltelli 采样、
//! 域外分支）由 `atlas-uq` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn pce_variance_is_the_parseval_identity() {
    // coeffs 含 c_0；V = Σ c_α² − c_0²。
    let coeffs = vec![
        1.0 / 3.0f64,
        2.0 * 5.0f64.sqrt() / 15.0,
        3.0f64.sqrt() / 5.0,
        2.0 * 7.0f64.sqrt() / 35.0,
    ];
    let variance = scalar(
        "pce_variance",
        &[Value::Vector(coeffs), Value::Scalar(1.0 / 3.0)],
    );
    assert!((variance - 73.0 / 315.0).abs() < 1e-12, "{variance}");
}

#[test]
fn sobol_share_and_truncation_residual() {
    let share = scalar("sobol_share", &[Value::Scalar(28.0), Value::Scalar(73.0)]);
    assert!((share - 28.0 / 73.0).abs() < 1e-15, "{share}");
    let residual = scalar(
        "pce_truncation_residual",
        &[Value::Scalar(73.0 / 315.0 - 4.0 / 175.0), Value::Scalar(73.0 / 315.0)],
    );
    assert!((residual - 4.0 / 175.0).abs() < 1e-15, "{residual}");
}

#[test]
fn morris_moments() {
    // μ* = mean|EE|。
    let mu = scalar("morris_mu_star", &[Value::Vector(vec![1.0, -1.0, 1.0])]);
    assert!((mu - 1.0).abs() < 1e-15, "{mu}");
    // σ 是总体标准差：sqrt(mean(ee²) − mean(ee)²)。
    let sigma = scalar("morris_sigma", &[Value::Vector(vec![1.0, -1.0, 1.0])]);
    assert!((sigma - (8.0f64 / 9.0).sqrt()).abs() < 1e-15, "{sigma}");
}

#[test]
fn tensor_quadrature_and_sampling_are_not_registered() {
    // 张量求积、multi-index 枚举、Saltelli 采样需要循环/期望原语 ⇒ 不进公式语言。
    for name in ["pce_coefficient", "sobol_total_index", "saltelli_total_index"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
