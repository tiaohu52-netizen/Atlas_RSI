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
    assert!((mp_density(1.0, 1.0, 1.0).unwrap() - expect).abs() < 1e-15);
}

#[test]
fn density_outside_support() {
    assert_eq!(mp_density(5.0, 1.0, 1.0).unwrap(), 0.0);
    assert_eq!(mp_density(-1.0, 1.0, 1.0).unwrap(), 0.0);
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
    assert_eq!(reference.provenance["source"], "formula_derivation");
    assert_eq!(reference.provenance["evaluator"], "atlas_formula");
    assert_eq!(
        reference.provenance["formula_bindings"]["moment2"],
        "spectral_mp_moment2"
    );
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


/// 迁移前手写式的测试副本（差分 oracle，不进生产源）：逐位对账公式库求值结果。
fn oracle_support(gamma: f64, sigma2: f64) -> (f64, f64, f64) {
    let sq = gamma.sqrt();
    let a = sigma2 * (1.0 - sq) * (1.0 - sq);
    let b = sigma2 * (1.0 + sq) * (1.0 + sq);
    let atom = if gamma > 1.0 { 1.0 - 1.0 / gamma } else { 0.0 };
    (a, b, atom)
}

fn oracle_density(x: f64, gamma: f64, sigma2: f64) -> f64 {
    let (a, b, _) = oracle_support(gamma, sigma2);
    if x < a || x > b {
        return 0.0;
    }
    if x == 0.0 {
        return if gamma == 1.0 { f64::INFINITY } else { 0.0 };
    }
    ((b - x) * (x - a)).sqrt() / (2.0 * PI * gamma * sigma2 * x)
}

fn oracle_moment(k: u32, gamma: f64, sigma2: f64) -> f64 {
    match k {
        0 => 1.0,
        1 => sigma2,
        2 => sigma2 * sigma2 * (1.0 + gamma),
        _ => unreachable!(),
    }
}

fn oracle_bbp(alpha: f64, gamma: f64) -> (f64, bool) {
    let edge = (1.0 + gamma.sqrt()).powi(2);
    if alpha <= 1.0 + gamma.sqrt() {
        (edge, false)
    } else {
        (alpha + gamma * alpha / (alpha - 1.0), true)
    }
}

/// 公式库求值 vs 迁移前手写闭式：正常值、边界值、退化输入与极端量纲逐位对账。
/// 差异只允许出现在公式库与 Rust 各自声明的奇异点（`x=0, gamma=1` 的 `+inf`）。
#[test]
fn delegated_closed_forms_match_handwritten_oracle_bit_for_bit() {
    let gammas = [
        1e-6, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.9, 0.999999, 1.0, 1.000001, 1.5, 2.0, 10.0, 1e3, 1e6,
    ];
    let sigmas = [1e-9, 1e-6, 0.1, 0.5, 1.0, 2.5, 1e3, 1e6];
    let mut max_support = 0.0f64;
    let mut max_moment = 0.0f64;
    let mut max_density = 0.0f64;
    let mut max_bbp = 0.0f64;
    let mut density_cases = 0usize;
    let mut support_cases = 0usize;
    for gamma in gammas {
        for sigma2 in sigmas {
            let (oa, ob, oat) = oracle_support(gamma, sigma2);
            let (a, b, at) = mp_support(gamma, sigma2).unwrap();
            assert_eq!(a.to_bits(), oa.to_bits(), "support_a γ={gamma} σ²={sigma2}");
            assert_eq!(b.to_bits(), ob.to_bits(), "support_b γ={gamma} σ²={sigma2}");
            assert_eq!(at.to_bits(), oat.to_bits(), "rank_atom γ={gamma} σ²={sigma2}");
            max_support = max_support
                .max((a - oa).abs())
                .max((b - ob).abs())
                .max((at - oat).abs());
            support_cases += 1;
            for k in 1..=2u32 {
                let expected = oracle_moment(k, gamma, sigma2);
                let value = mp_moment(k, gamma, sigma2).unwrap();
                assert_eq!(value.to_bits(), expected.to_bits(), "moment{k} γ={gamma} σ²={sigma2}");
                max_moment = max_moment.max((value - expected).abs());
            }
            let xs = [
                0.0,
                -1.0,
                0.25 * oa,
                oa,
                0.5 * (oa + ob),
                ob,
                1.5 * ob,
                oa - 1e-300,
                ob + 1e-300,
            ];
            for x in xs {
                let expected = oracle_density(x, gamma, sigma2);
                let value = mp_density(x, gamma, sigma2).unwrap();
                assert_eq!(value.to_bits(), expected.to_bits(), "density x={x} γ={gamma} σ²={sigma2}");
                if value.is_finite() && expected.is_finite() {
                    max_density = max_density.max((value - expected).abs());
                }
                density_cases += 1;
            }
        }
        let threshold = 1.0 + gamma.sqrt();
        for alpha in [1e-6, 0.5, 1.0, threshold, threshold + 1e-6, 2.0 + threshold, 10.0] {
            let (expected, expected_spike) = oracle_bbp(alpha, gamma);
            let (value, spike) = bbp_limit(alpha, gamma).unwrap();
            assert_eq!(value.to_bits(), expected.to_bits(), "bbp value α={alpha} γ={gamma}");
            assert_eq!(spike, expected_spike, "bbp spike α={alpha} γ={gamma}");
            if value.is_finite() {
                max_bbp = max_bbp.max((value - expected).abs());
            }
        }
    }
    eprintln!(
        "w88 bit-diff: support_cases={support_cases} density_cases={density_cases} \
         max_support={max_support:.3e} max_moment={max_moment:.3e} \
         max_density={max_density:.3e} max_bbp={max_bbp:.3e}"
    );
}

/// provenance 的每个 formula_id 都在公式库里可求值：说法可解析，不是空名单。
#[test]
fn provenance_formulas_are_registered_and_evaluable() {
    let cases = [
        ("spectral_mp_support_a", vec![0.5, 1.0]),
        ("spectral_mp_support_b", vec![0.5, 1.0]),
        ("spectral_rank_atom", vec![2.0]),
        ("spectral_mp_moment1", vec![0.5, 1.0]),
        ("spectral_mp_moment2", vec![0.5, 1.0]),
        ("spectral_mp_density", vec![1.0, 1.0, 1.0]),
        ("spectral_bbp_limit", vec![3.0, 0.5]),
    ];
    for (name, args) in cases {
        let values: Vec<atlas_formula::Value> =
            args.into_iter().map(atlas_formula::Value::Scalar).collect();
        assert!(
            matches!(atlas_formula::library().eval(name, &values), Some(Ok(_))),
            "{name} 应可求值"
        );
    }
}

/// 极端量纲：σ² 小到分子与分母同时下溢时，密度求值具名失败（旧式给 NaN）。
#[test]
fn subnormal_variance_density_is_a_named_failure() {
    let x = 2e-300f64;
    let gamma = 1.0f64;
    let sigma2 = 1e-300f64;
    assert!(oracle_density(x, gamma, sigma2).is_nan());
    assert!(matches!(
        mp_density(x, gamma, sigma2),
        Err(SpectralError::Undetermined(_))
    ));
}

/// 极端量纲：σ² 与 gamma 同取 1e6 量级时，支撑 / 矩 / BBP 仍逐位一致。
#[test]
fn extreme_scale_support_and_moments_match_oracle_bits() {
    for (gamma, sigma2) in [(1e6, 1e6), (1e-6, 1e6), (1e6, 1e-6), (1e3, 1e-3)] {
        let (oa, ob, oat) = oracle_support(gamma, sigma2);
        let (a, b, at) = mp_support(gamma, sigma2).unwrap();
        assert_eq!(a.to_bits(), oa.to_bits());
        assert_eq!(b.to_bits(), ob.to_bits());
        assert_eq!(at.to_bits(), oat.to_bits());
        for k in 1..=2u32 {
            assert_eq!(
                mp_moment(k, gamma, sigma2).unwrap().to_bits(),
                oracle_moment(k, gamma, sigma2).to_bits()
            );
        }
    }
    let threshold = 1.0 + 1e6f64.sqrt();
    for alpha in [1e-6, 1.0, threshold, threshold + 1e-6, 10.0] {
        assert_eq!(
            bbp_limit(alpha, 1e6).unwrap().0.to_bits(),
            oracle_bbp(alpha, 1e6).0.to_bits()
        );
    }
}
