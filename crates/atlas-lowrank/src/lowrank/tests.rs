use super::*;

fn geometric(sigma1: f64, rho: f64, p: usize) -> Vec<f64> {
    (0..p).map(|i| sigma1 * rho.powi(i as i32)).collect()
}

#[test]
fn geometric_tail_closed_form() {
    // σ_i = σ_1 ρ^{i-1}：E_F(r)² = σ_1² ρ^{2r}(1−ρ^{2(p−r)})/(1−ρ²)
    let (sigma1, rho, p) = (2.0, 0.5, 8);
    let sigma = geometric(sigma1, rho, p);
    let r = 3;
    let expect_sq = sigma1 * sigma1 * rho.powi(2 * r as i32)
        * (1.0 - rho.powi(2 * (p - r) as i32))
        / (1.0 - rho * rho);
    assert!((tail_frobenius(&sigma, r).unwrap() - expect_sq.sqrt()).abs() < 1e-12);
    // E_2(r) = σ_1 ρ^r
    assert!((tail_spectral(&sigma, r).unwrap() - sigma1 * rho.powi(r as i32)).abs() < 1e-12);
    // E_*(r) = σ_1 ρ^r (1−ρ^{p−r})/(1−ρ)
    let expect_nuclear = sigma1 * rho.powi(r as i32) * (1.0 - rho.powi((p - r) as i32)) / (1.0 - rho);
    assert!((tail_nuclear(&sigma, r).unwrap() - expect_nuclear).abs() < 1e-12);
}

#[test]
fn spectral_tail_at_full_rank_is_zero() {
    let sigma = vec![3.0, 2.0, 1.0];
    assert_eq!(tail_spectral(&sigma, 3).unwrap(), 0.0);
    assert_eq!(tail_frobenius(&sigma, 3).unwrap(), 0.0);
    assert_eq!(tail_nuclear(&sigma, 3).unwrap(), 0.0);
}

#[test]
fn required_rank_matches_closed_form() {
    let sigma = geometric(2.0, 0.5, 8);
    // ε=0.5：E_2(r)=2·0.5^r ≤ 0.5 ⇒ r ≥ 2
    assert_eq!(required_rank(&sigma, 0.5, Norm::Spectral).unwrap(), 2);
    // ε=2.0：E_2(0)=2 ≤ 2 ⇒ r=0
    assert_eq!(required_rank(&sigma, 2.0, Norm::Spectral).unwrap(), 0);
    // ε=0.0：只有 r=p 时尾部为 0
    assert_eq!(required_rank(&sigma, 0.0, Norm::Spectral).unwrap(), 8);
}

#[test]
fn rank_interval_weyl() {
    let sigma = vec![5.0, 4.0, 3.0, 2.0, 1.0];
    // τ=2.5, η=0.6：#{σ>3.1}=2, #{σ>1.9}=4
    assert_eq!(rank_interval(&sigma, 2.5, 0.6).unwrap(), [2, 4]);
}

#[test]
fn subspace_bound_requires_positive_gap() {
    assert_eq!(subspace_bound(0.5, 0.1).unwrap(), 0.25);
    assert!(matches!(
        subspace_bound(0.1, 0.5),
        Err(LowrankError::Undetermined(_))
    ));
    assert!(matches!(
        subspace_bound(0.5, 0.5),
        Err(LowrankError::Undetermined(_))
    ));
}

#[test]
fn non_descending_spectrum_is_rejected() {
    let sigma = vec![1.0, 3.0, 2.0];
    assert!(matches!(
        check_spectrum(&sigma),
        Err(LowrankError::Missing(_))
    ));
}

#[test]
fn request_ready_carries_all_quantities() {
    let request = LowrankRequest {
        spectrum: geometric(2.0, 0.5, 8),
        norm: Norm::Frobenius,
        rank_budget: Some(3),
        target_precision: Some(0.5),
        perturbation_bound: Some(0.2),
        rank_threshold: None,
        cluster_index: Some(2),
    };
    let bound = evaluate_lowrank(&request).unwrap();
    assert_eq!(bound.spectrum_len, 8);
    assert!(bound.tail_error.is_some());
    // E_F(2)=0.577 > 0.5，E_F(3)=0.289 ≤ 0.5 ⇒ r_min=3
    assert_eq!(bound.required_rank, Some(3));
    assert!(bound.subspace_bound.is_some());
    assert_eq!(bound.status, "ready");
}

#[test]
fn wide_rank_interval_is_undetermined() {
    let request = LowrankRequest {
        spectrum: vec![5.0, 4.0, 3.0, 2.0, 1.0],
        norm: Norm::Spectral,
        rank_budget: Some(1),
        target_precision: None,
        perturbation_bound: Some(0.6),
        rank_threshold: Some(2.5),
        cluster_index: None,
    };
    let bound = evaluate_lowrank(&request).unwrap();
    assert_eq!(bound.status, "undetermined");
    assert!(bound
        .reason
        .as_ref()
        .unwrap()
        .contains("rank_not_identifiable"));
    // 区间仍保留
    assert_eq!(bound.rank_interval, Some([2, 4]));
}
