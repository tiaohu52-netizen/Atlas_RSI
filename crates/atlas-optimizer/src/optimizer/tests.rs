use super::*;

#[test]
    fn gd_rate_and_optimal() {
        let lambdas = [0.5, 1.0, 2.0];
        // eta=0.5: |1-0.25|, |1-0.5|, |1-1| → max 0.75
        assert!((gd_rate(&lambdas, 0.5).unwrap() - 0.75).abs() < 1e-12);
        let (eta_star, rho_star) = gd_optimal(0.5, 2.0).unwrap();
        assert!((eta_star - 0.8).abs() < 1e-12);
        assert!((rho_star - 0.6).abs() < 1e-12);
    }

    #[test]
    fn hb_mode_radius_and_boundaries() {
        // s=1, beta=0.5：r² - 0.5r + 0.5，复根，模 sqrt(0.5)
        let r = hb_mode_radius(1.0, 0.5).unwrap();
        assert!((r - 0.5f64.sqrt()).abs() < 1e-12);
        let (lo, hi, ceiling) = hb_critical_boundaries(0.25).unwrap();
        assert!((lo - 0.25).abs() < 1e-12);
        assert!((hi - 2.25).abs() < 1e-12);
        assert!((ceiling - 2.5).abs() < 1e-12);
    }

    #[test]
    fn hb_optimal_polyak() {
        let (eta, beta, rho) = hb_optimal(0.5, 2.0).unwrap();
        assert!(eta > 0.0 && beta >= 0.0 && beta < 1.0 && rho >= 0.0 && rho < 1.0);
        // 重球最优率 (√κ−1)/(√κ+1)，κ=4 ⇒ 1/3（与 GD 最优率 0.6 不同）
        assert!((rho - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn jury_stable_cases() {
        // r - 0.5 → 根 0.5，稳定
        assert!(jury_stable(&[0.5, 1.0]).unwrap());
        // r + 1.5 → 根 -1.5，不稳定
        assert!(!jury_stable(&[1.5, 1.0]).unwrap());
    }

    #[test]
    fn adam_gain_and_noise_ball() {
        let gain = adam_effective_gain(2.0, 0.5, 0.1, 1e-8).unwrap();
        assert!((gain - 0.1 * 2.0 / (2.0 * 0.5 + 1e-8)).abs() < 1e-12);
        let ball = adam_noise_ball_radius(0.1, 2.0, 1e-8).unwrap();
        assert!((ball - (0.1 * 2.0 - 2e-8) / 4.0).abs() < 1e-12);
        // ηλ/ε = 0.2/1e-8 ≫ 2 ⇒ 原点不稳定
        assert_eq!(adam_origin_stable(0.1, 2.0, 1e-8).unwrap(), false);
        assert_eq!(adam_origin_stable(0.1, 2.0, 0.2).unwrap(), true);
    }

    #[test]
    fn sgd_stationary_rms_domain() {
        let rms = sgd_stationary_rms(1.0, 0.5, 0.1).unwrap();
        assert!((rms - 0.1f64 * (0.5f64 / (1.0 * 1.5)).sqrt()).abs() < 1e-12);
        assert!(matches!(
            sgd_stationary_rms(1.0, 3.0, 0.1),
            Err(OptimizerError::Undetermined(_))
        ));
    }

    #[test]
    fn stability_ready_and_critical() {
        let spectrum = CurvatureSpectrum {
            schema: crate::SCHEMA_CURVATURE_SPECTRUM.into(),
            lambdas: Some(vec![0.5, 1.0, 2.0]),
            bounds: None,
            recurrence_form: "heavy_ball".into(),
            // η=0.4 ⇒ s ∈ {0.2, 0.4, 0.8}，不落在临界边界 {0.25, 2.25, 2.5} 上
            eta: Some(0.4),
            beta: Some(0.25),
            adam: None,
            linearization_valid: Some(true),
        };
        let stability = evaluate_update_stability(&spectrum).unwrap();
        assert_eq!(stability.status, "ready");
        assert_eq!(stability.stable, Some(true));
        assert!(stability.margin.unwrap() > 0.0);

        // ηλ = 2.5 = ceiling ⇒ marginal
        let critical = CurvatureSpectrum {
            eta: Some(1.25),
            beta: Some(0.25),
            ..spectrum
        };
        let stability = evaluate_update_stability(&critical).unwrap();
        assert_eq!(stability.status, "marginal");
    }

    #[test]
    fn singular_hessian_is_undetermined() {
        assert!(matches!(
            gd_optimal(0.0, 2.0),
            Err(OptimizerError::Undetermined(_))
        ));
        assert!(matches!(
            hb_optimal(-1.0, 2.0),
            Err(OptimizerError::Undetermined(_))
        ));
    }

    #[test]
    fn rate_and_precondition_ready() {
        let spectrum = CurvatureSpectrum {
            schema: crate::SCHEMA_CURVATURE_SPECTRUM.into(),
            lambdas: Some(vec![0.5, 1.0, 2.0]),
            bounds: None,
            recurrence_form: "gd".into(),
            eta: Some(0.5),
            // 纯 GD 没有动量：β 按声明的 0.0 显式给出，不折叠到 0.0。
            beta: Some(0.0),
            adam: None,
            linearization_valid: Some(true),
        };
        let rate = evaluate_convergence_rate(&spectrum).unwrap();
        assert_eq!(rate.status, "ready");
        assert!((rate.rate.unwrap() - 0.75).abs() < 1e-12);

        let adam_spectrum = CurvatureSpectrum {
            recurrence_form: "adam_diag".into(),
            adam: Some(AdamParams {
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
            }),
            ..spectrum
        };
        let precondition = evaluate_adam_precondition(&adam_spectrum).unwrap();
        assert_eq!(precondition.status, "ready");
        assert_eq!(precondition.gain_curve.len(), 3);
        assert!(precondition.kappa_eff.unwrap() >= 1.0);
    }
