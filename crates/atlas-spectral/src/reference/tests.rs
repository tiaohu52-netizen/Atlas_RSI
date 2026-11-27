use super::*;

#[test]
fn support_gamma1() {
    assert_eq!(mp_support(1.0, 1.0).unwrap(), (0.0, 4.0, 0.0));
}

#[test]
fn support_gamma2_atom() {
    let (a, b, atom) = mp_support(2.0, 1.0).unwrap();
    assert!((a - (1.0 - 2.0f64.sqrt()).powi(2)).abs() < 1e-15);
    assert!((b - (1.0 + 2.0f64.sqrt()).powi(2)).abs() < 1e-15);
    assert!((atom - 0.5).abs() < 1e-15);
}

#[test]
fn support_invalid() {
    assert!(matches!(
        mp_support(0.0, 1.0),
        Err(SpectralError::Undetermined(_))
    ));
    assert!(matches!(
        mp_support(-1.0, 1.0),
        Err(SpectralError::Undetermined(_))
    ));
    assert!(matches!(
        mp_support(1.0, 0.0),
        Err(SpectralError::Undetermined(_))
    ));
    assert!(matches!(
        mp_support(f64::NAN, 1.0),
        Err(SpectralError::Undetermined(_))
    ));
}

#[test]
fn cdf_gamma1_hand() {
    // 手算 F(1) = 1/3 + sqrt(3)/(2 pi)
    let hand = 1.0 / 3.0 + 3.0f64.sqrt() / (2.0 * PI);
    assert!((mp_cdf_gamma1(1.0) - hand).abs() < 1e-15);
    assert_eq!(mp_cdf_gamma1(0.0), 0.0);
    assert_eq!(mp_cdf_gamma1(4.0), 1.0);
    assert!((mp_cdf_gamma1(2.0) - 0.8183098861837907).abs() < 1e-12);
}

#[test]
fn cdf_atom_gamma2() {
    let a = (1.0 - 2.0f64.sqrt()).powi(2);
    let b = (1.0 + 2.0f64.sqrt()).powi(2);
    assert!((mp_cdf(0.0, 2.0, 1.0) - 0.5).abs() < 1e-12);
    assert!((mp_cdf(0.5 * a, 2.0, 1.0) - 0.5).abs() < 1e-12);
    assert!((mp_cdf(b, 2.0, 1.0) - 1.0).abs() < 1e-12);
    assert!(mp_cdf(-0.1, 2.0, 1.0) == 0.0);
}

#[test]
fn moments_closed_form() {
    assert_eq!(mp_moment(0, 1.0, 1.0).unwrap(), 1.0);
    assert_eq!(mp_moment(1, 1.0, 1.0).unwrap(), 1.0);
    assert_eq!(mp_moment(2, 1.0, 1.0).unwrap(), 2.0);
    assert_eq!(mp_moment(2, 2.0, 1.0).unwrap(), 3.0);
    assert!((mp_moment(0, 0.5, 1.0).unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn density_at_one() {
    let expect = 3.0f64.sqrt() / (2.0 * PI);
    assert!((mp_density(1.0, 1.0, 1.0) - expect).abs() < 1e-15);
}

#[test]
fn density_outside_support() {
    assert_eq!(mp_density(5.0, 1.0, 1.0), 0.0);
    assert_eq!(mp_density(-1.0, 1.0, 1.0), 0.0);
}

#[test]
fn exact_m2_identities() {
    assert!((wishart_exact_m2(256, 128, 1.0, 3.0).unwrap() - 1.50390625).abs() < 1e-12);
    assert!((wishart_exact_m2(256, 128, 1.0, 1.0).unwrap() - 1.49609375).abs() < 1e-12);
    assert!(matches!(
        wishart_exact_m2(0, 128, 1.0, 3.0),
        Err(SpectralError::Missing(_))
    ));
}

#[test]
fn bbp_threshold() {
    let gamma: f64 = 0.5;
    let edge = (1.0 + gamma.sqrt()).powi(2);
    assert_eq!(bbp_limit(1.2, gamma).unwrap(), (edge, false));
    assert!((bbp_limit(3.0, gamma).unwrap().0 - 3.75).abs() < 1e-12);
    assert!(bbp_limit(3.0, gamma).unwrap().1);
}

#[test]
fn johnstone_centering_values() {
    let (mu, sigma) = johnstone_centering(256, 128).unwrap();
    assert!((mu - 2.907542).abs() < 1e-5);
    assert!((sigma - 0.056752).abs() < 1e-5);
}

#[test]
fn request_missing_and_heavy_tail() {
    let empty = ReferenceRequest {
        gamma: None,
        sigma2: None,
        population_spectrum: None,
        moment_decl: None,
        normalization: None,
        n: None,
        p: None,
    };
    assert!(matches!(
        evaluate_reference(&empty),
        Err(SpectralError::Missing(_))
    ));

    let heavy = ReferenceRequest {
        gamma: Some(0.5),
        sigma2: Some(1.0),
        population_spectrum: None,
        moment_decl: Some(json!({"variance_finite": false})),
        normalization: None,
        n: None,
        p: None,
    };
    assert!(matches!(
        evaluate_reference(&heavy),
        Err(SpectralError::Undetermined(_))
    ));
}

#[test]
fn request_ready_carries_declared_provenance() {
    let request = ReferenceRequest {
        gamma: Some(0.5),
        sigma2: Some(1.0),
        population_spectrum: Some(json!({"kind": "delta", "mass": 1.0})),
        moment_decl: Some(json!({"mu4": 3.0, "variance_finite": true})),
        normalization: Some("trace_over_p".into()),
        n: Some(256),
        p: Some(128),
    };
    let reference = evaluate_reference(&request).unwrap();
    assert_eq!(reference.status, "ready");
    assert_eq!(reference.family, "marchenko_pastur");
    assert_eq!(reference.provenance["estimator"], "analytic_null_model");
    assert_eq!(reference.provenance["normalization"], "trace_over_p");
    assert!((reference.moment2 - 1.5).abs() < 1e-12);
}

#[test]
fn cdf_is_a_probability_for_every_gamma() {
    // γ≤1 时连续部分承载全部质量，γ>1 时余下质量在 0 处原子：两端相加必须是 1。
    for gamma in [0.25, 0.5, 0.9, 1.0, 1.5, 2.0] {
        for sigma2 in [0.7, 1.0, 2.5] {
            let (_, b, atom) = mp_support(gamma, sigma2).unwrap();
            assert_eq!(mp_cdf(-1.0, gamma, sigma2), 0.0, "γ={gamma}");
            assert!(
                (mp_cdf(0.0, gamma, sigma2) - atom).abs() < 1e-12,
                "γ={gamma} σ²={sigma2}: CDF(0) 必须是 0 处原子 {atom}"
            );
            assert!(
                (mp_cdf(b, gamma, sigma2) - 1.0).abs() < 1e-9,
                "γ={gamma} σ²={sigma2}: CDF(支撑上端)={}，必须为 1",
                mp_cdf(b, gamma, sigma2)
            );
        }
    }
}

#[test]
fn general_quadrature_matches_gamma1_closed_form() {
    // 独立金标：γ=1、σ²=1 的闭式 CDF 对本 crate 的 theta 求积。
    let (a, b, atom) = mp_support(1.0, 1.0).unwrap();
    assert_eq!((a, b, atom), (0.0, 4.0, 0.0));
    for x in [0.01, 0.25, 1.0, 2.0, 3.0, 3.9, 3.999] {
        let quadrature = atom + mp_cdf_continuous_general(x, a, b, 1.0, 1.0);
        let closed = mp_cdf_gamma1(x);
        assert!(
            (quadrature - closed).abs() < 1e-9,
            "x={x}: 求积 {quadrature} vs 闭式 {closed}"
        );
    }
}

#[test]
fn cdf_gamma1_matches_k9_python_reference() {
    // 跨语言外部金标：K9 报告 demo/results.json（Python 独立实现，2026-11-07），
    // x=[0.5, 1, 2, 3, 3.9] 的闭式与数值求积两套读数。
    let closed_ref = [
        0.4405956558365121,
        0.6089977810442294,
        0.8183098861837907,
        0.9423311143775627,
        0.9983096060001498,
    ];
    let numeric_ref = [
        0.4405956558365124,
        0.6089977810442302,
        0.8183098861837927,
        0.9423311143775657,
        0.9983096060001522,
    ];
    let (a, b, atom) = mp_support(1.0, 1.0).unwrap();
    for (index, x) in [0.5, 1.0, 2.0, 3.0, 3.9].into_iter().enumerate() {
        assert!(
            (mp_cdf_gamma1(x) - closed_ref[index]).abs() < 1e-15,
            "x={x}: Rust 闭式 vs K9 Python 闭式"
        );
        let quadrature = atom + mp_cdf_continuous_general(x, a, b, 1.0, 1.0);
        assert!(
            (quadrature - numeric_ref[index]).abs() < 1e-9,
            "x={x}: Rust 求积 {quadrature} vs K9 Python 数值 {}",
            numeric_ref[index]
        );
    }
}

#[test]
fn moments_match_tail_integral_identities() {
    // 对非负随机变量：E[X]=∫(1−F)，E[X²]=2∫x(1−F)。与矩闭式互相印证。
    fn tail_integral(gamma: f64, sigma2: f64, weighted: bool) -> f64 {
        let (a, b, _) = mp_support(gamma, sigma2).unwrap();
        let n = 320usize;
        let half_pi = std::f64::consts::FRAC_PI_2;
        let dphi = half_pi / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let phi = i as f64 * dphi;
            let (s, c) = (phi.sin(), phi.cos());
            let x = a + (b - a) * s * s;
            let tail = 1.0 - mp_cdf(x, gamma, sigma2);
            let weight = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let g = if weighted { 2.0 * x * tail } else { tail };
            sum += weight * g * 2.0 * (b - a) * s * c;
        }
        sum * dphi / 3.0
    }
    for gamma in [0.25, 0.5, 1.0, 2.0] {
        let sigma2 = 0.7;
        let (a, _, atom) = mp_support(gamma, sigma2).unwrap();
        // [0,a) 段：F 恒为 0 处原子（γ>1）或 0（γ≤1），按段计入；
        // [a,b] 段用 theta 替换求积。
        let m1 = a * (1.0 - atom) + tail_integral(gamma, sigma2, false);
        let m2 = a * a * (1.0 - atom) + tail_integral(gamma, sigma2, true);
        assert!(
            (m1 - mp_moment(1, gamma, sigma2).unwrap()).abs() < 1e-6,
            "γ={gamma}: 尾积分 E[X]={m1} vs 闭式 {}",
            mp_moment(1, gamma, sigma2).unwrap()
        );
        assert!(
            (m2 - mp_moment(2, gamma, sigma2).unwrap()).abs() < 1e-5,
            "γ={gamma}: 尾积分 E[X²]={m2} vs 闭式 {}",
            mp_moment(2, gamma, sigma2).unwrap()
        );
    }
}
