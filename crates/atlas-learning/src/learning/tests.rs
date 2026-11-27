use super::*;

#[test]
fn vc_bound_matches_closed_form() {
    // n=1000, d_vc=50, δ=0.05：手算对照
    let value = vc_bound(1000, 50, 0.05).unwrap();
    let expect = ((8.0f64 / 1000.0) * (50.0 * ((2.0f64 * 1000.0 / 50.0).ln() + 1.0) + (4.0f64 / 0.05).ln())).sqrt();
    assert!((value - expect).abs() < 1e-12);
    assert!(value > 0.0);
}

#[test]
fn vc_bound_rejects_d_vc_above_2n() {
    assert!(matches!(
        vc_bound(10, 21, 0.05),
        Err(LearningError::Undetermined(_))
    ));
}

#[test]
fn massart_and_norm_rademacher() {
    let massart = massart_rademacher_bound(100, 2.0, 250).unwrap();
    assert!((massart - 2.0 * (2.0 * (2.0 * 100.0f64).ln() / 250.0).sqrt()).abs() < 1e-12);
    // 回归对照：K83 §7 的精确枚举反例（N=2, n=2, F={(1,1),(1,-1)}, c=1）。
    let (exact, log_n, log_2n) = massart_two_sided_counterexample();
    assert_eq!(exact, 1.0);
    assert!(log_n < exact, "ln N 形式 {log_n} 违反精确值 {exact}");
    assert!(log_2n >= exact, "ln(2N) 形式 {log_2n} 必须盖住精确值 {exact}");
    let norm = norm_rademacher_bound(1.0, 4.0, 100).unwrap();
    assert!((norm - 0.4).abs() < 1e-12);
}

#[test]
fn kl_gaussian_same_distribution_is_zero() {
    let kl = kl_gaussian(0.5, 2.0, 0.5, 2.0).unwrap();
    assert!(kl.abs() < 1e-12);
}

#[test]
fn pac_bayes_bound_positive() {
    let value = pac_bayes_bound(1000, 2.0, 0.05).unwrap();
    assert!(value > 0.0);
}

#[test]
fn stability_closed_form() {
    let beta = stability_beta(2.0, 0.5, 100).unwrap();
    assert!((beta - 0.08).abs() < 1e-12);
    let bound = stability_bound(2.0, 0.5, 100, 1.0, 0.05).unwrap();
    let expect = 2.0 * 0.08 + (4.0 * 100.0 * 0.08 + 1.0) * ((1.0 / 0.05f64).ln() / (2.0 * 100.0)).sqrt();
    assert!((bound - expect).abs() < 1e-12);
    assert!(matches!(
        stability_beta(2.0, 0.0, 100),
        Err(LearningError::Undetermined(_))
    ));
}

#[test]
fn fano_and_le_cam() {
    // M=2, I=0 ⇒ 1 − 1/ln2 < 0（空泛下界）
    let fano = fano_lower_bound(2, 0.0).unwrap();
    assert!(fano < 0.0);
    assert!((le_cam_lower_bound(0.2).unwrap() - 0.4).abs() < 1e-12);
    assert!(matches!(
        le_cam_lower_bound(1.5),
        Err(LearningError::Undetermined(_))
    ));
    assert!(matches!(
        fano_lower_bound(1, 0.0),
        Err(LearningError::Missing(_))
    ));
}

#[test]
fn nfl_is_exact_half() {
    assert_eq!(nfl_average_error(), 0.5);
}

#[test]
fn vc_dimension_upper_bound_closed_form() {
    let value = vc_dimension_upper_bound(1000, 12, 1.0).unwrap();
    let wl = 12000.0f64;
    assert!((value - wl * wl.ln()).abs() < 1e-9, "{value} vs {}", wl * wl.ln());
}

#[test]
fn bound_request_ready() {
    let request = BoundRequest {
        family: BoundFamily::Vc,
        n: Some(1000),
        d_vc: Some(50),
        delta: Some(0.05),
        ..empty_request()
    };
    let bound = evaluate_bound(&request).unwrap();
    assert_eq!(bound.status, "ready");
    assert!(bound.bound_value.is_some());
    assert!(!bound.vacuous);
    assert_eq!(bound.family, BoundFamily::Vc);
}

#[test]
fn gap_ready_and_violated() {
    let gap = evaluate_gap(Some(0.5), Some(0.3), false).unwrap();
    assert_eq!(gap.status, "ready");
    assert!((gap.gap.unwrap() - 0.2).abs() < 1e-12);
    assert_eq!(gap.bound_holds, Some(true));

    assert!(matches!(
        evaluate_gap(Some(0.2), Some(0.3), false),
        Err(LearningError::Undetermined(_))
    ));
    assert!(matches!(
        evaluate_gap(Some(0.5), Some(0.3), true),
        Err(LearningError::Undetermined(_))
    ));
}

#[test]
fn grades_are_distinct() {
    assert_eq!(evaluate_grade("vc_upper_bound").grade, Grade::ComputableFromKa0Ka1);
    assert_eq!(evaluate_grade("empirical_rademacher").grade, Grade::NeedsBackend);
    assert_eq!(evaluate_grade("empirical_rademacher").required_level.as_deref(), Some("L1"));
    assert_eq!(evaluate_grade("nope").grade, Grade::Undetermined);
}

fn empty_request() -> BoundRequest {
    BoundRequest {
        family: BoundFamily::Nfl,
        n: None,
        d_vc: None,
        num_hypotheses: None,
        c: None,
        b: None,
        x_max: None,
        kl: None,
        lipschitz: None,
        lambda: None,
        l_max: None,
        delta: None,
        mutual_info: None,
        total_variation: None,
        weights: None,
        layers: None,
        constant: None,
    }
}
