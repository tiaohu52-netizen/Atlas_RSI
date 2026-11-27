//! K71 接入：长度外推公式（`formulas/extrap.atlas`）是数据，由通用求值器执行。
//!
//! 期望值取自 K71 §7.1 的实测对照表与手算值，不复用被测内核。
//! 不在公式语言里的部分（ALiBi 斜率梯、截断几何闭式、RoPE 谱与可判别性的变量指数、
//! 域外分支）由 `atlas-extrap` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn null_reference_matches_hand_values() {
    // H_null = ln L。
    let h = scalar("length_null_entropy", &[Value::Scalar(4096.0)]);
    assert!((h - 4096.0f64.ln()).abs() < 1e-15, "{h}");
    // M_null = (D+1)/L：D=16, L=4096 ⇒ 17/4096。
    let m = scalar(
        "length_null_mass",
        &[Value::Scalar(16.0), Value::Scalar(4096.0)],
    );
    assert!((m - 17.0 / 4096.0).abs() < 1e-15, "{m}");
    // TV_null = 2(1 − L_t/L_x)：2(1 − 4096/1e5) = 1.918080。
    let tv = scalar(
        "length_tv_null",
        &[Value::Scalar(4096.0), Value::Scalar(100_000.0)],
    );
    assert!((tv - 1.918080).abs() < 1e-12, "{tv}");
}

#[test]
fn asymptotic_half_mass_distance() {
    // D_{1/2}(0.5, ∞) = ln2/0.5 − 1 = 0.3862943611198906。
    let half = scalar("length_half_mass_asymptotic", &[Value::Scalar(0.5)]);
    assert!((half - (2.0f64.ln() / 0.5 - 1.0)).abs() < 1e-15, "{half}");
}

#[test]
fn geo_mean_stretch_closed_forms() {
    // PI 恒为 s；NTK 恒为 √s（与 d 无关）。
    let pi = scalar("length_geo_mean_stretch_pi", &[Value::Scalar(8.0)]);
    assert!((pi - 8.0).abs() < 1e-15, "{pi}");
    let ntk = scalar("length_geo_mean_stretch_ntk", &[Value::Scalar(8.0)]);
    assert!((ntk - 8.0f64.sqrt()).abs() < 1e-15, "{ntk}");
}

#[test]
fn variable_exponent_forms_are_not_registered() {
    // ALiBi 斜率 2^{−8h/n}、截断几何 r^Δ、RoPE 的 θ_j=b^{−2j/d} 都含变量指数
    // （`pow` 只收数字字面量）⇒ 不进公式语言。
    for name in [
        "length_alibi_slopes",
        "length_truncated_entropy",
        "length_rope_thetas",
        "length_discriminability",
    ] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
