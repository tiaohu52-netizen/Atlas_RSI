//! X5 接入测试：闭式参照全部手算，独立于被测实现（移植自 probe 的 closed_form 测试）。

use crate::attribution::*;
use crate::{NON_AUTHORITIES, OPERATIONS, SCHEMA_ATTRIBUTION};

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

#[test]
fn influence_recovers_scalar_closed_form() {
    // H=2, g_train=3, g_test=4 => I = -(4*3/2) = -6.
    let v = influence_from_terms(&[4.0], &[3.0], &[vec![2.0]], 0.0).unwrap();
    approx(v, -6.0, 1e-15);
}

#[test]
fn damping_changes_influence_as_declared() {
    // H=1, damping=1, both grads=2 => I = -(2*2/2) = -2.
    let v = influence_from_terms(&[2.0], &[2.0], &[vec![1.0]], 1.0).unwrap();
    approx(v, -2.0, 1e-15);
}

#[test]
fn singular_hessian_is_error_not_zero() {
    assert!(influence_from_terms(&[1.0], &[1.0], &[vec![0.0]], 0.0).is_err());
}

#[test]
fn self_influence_is_nonpositive_for_positive_definite_hessian() {
    let v = self_influence_from_terms(&[2.0, 1.0], &[vec![3.0, 0.0], vec![0.0, 5.0]], 0.0).unwrap();
    assert!(v <= 0.0);
    approx(v, -(4.0 / 3.0 + 1.0 / 5.0), 1e-15);
}

#[test]
fn integrated_gradients_completeness_for_linear_margin() {
    // h=[2,3], h'=0, w=[5,-1] => IG=[10,-3], sum equals m(h)-m(h')=7.
    let w = [5.0, -1.0];
    let ig = integrated_gradients(&[2.0, 3.0], &[0.0, 0.0], 7, |_p| w.to_vec()).unwrap();
    approx(ig[0], 10.0, 1e-15);
    approx(ig[1], -3.0, 1e-15);
    approx(ig.iter().sum::<f64>(), 7.0, 1e-15);
}

#[test]
fn ig_baseline_is_an_explicit_input() {
    // Shifting the baseline changes IG, never silently replaced by population mean.
    let w = [5.0, -1.0];
    let a = integrated_gradients(&[2.0, 3.0], &[0.0, 0.0], 1, |_p| w.to_vec()).unwrap();
    let b = integrated_gradients(&[2.0, 3.0], &[1.0, 1.0], 1, |_p| w.to_vec()).unwrap();
    assert_ne!(a, b);
    approx(b[0], 5.0, 1e-15);
    approx(b[1], -2.0, 1e-15);
}

#[test]
fn clean_channel_ablation_is_specific() {
    let h = [2.0, 3.0];
    let w = [5.0, -1.0];
    approx(ablation_effect(&h, &w, 0).unwrap(), -10.0, 1e-15);
    approx(ablation_effect(&h, &w, 1).unwrap(), 3.0, 1e-15);
}

#[test]
fn dead_unit_ablation_is_exact_zero() {
    let h = [2.0, 3.0, 0.0];
    let w = [5.0, -1.0, 9.0];
    approx(ablation_effect(&h, &w, 2).unwrap(), 0.0, 0.0);
}

#[test]
fn redundant_channels_are_not_a_unique_location() {
    // Each member carries half; single ablation is insufficient, joint is necessary.
    let verdict = localize(&[0, 1], &[-1.0, -1.0], -2.0, 2.0, 0.75).unwrap();
    assert_eq!(verdict, LocalizationVerdict::RedundantOrDistributed);
}

#[test]
fn single_necessary_channel_is_supported() {
    let verdict = localize(&[0], &[-2.0, 0.0], -2.0, 2.0, 0.75).unwrap();
    assert_eq!(verdict, LocalizationVerdict::Supported);
}

#[test]
fn zero_margin_cannot_localize() {
    let verdict = localize(&[0], &[-1.0], -1.0, 0.0, 0.75).unwrap();
    assert_eq!(verdict, LocalizationVerdict::Undetermined);
}

#[test]
fn missing_ablation_backend_preserves_attribution() {
    match localization_status(true, true, false) {
        Status::NeedsBackend {
            missing,
            already_computed,
            ..
        } => {
            assert!(missing.contains("ablation"));
            assert!(already_computed.contains("attribution"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn contract_is_read_only_and_separates_estimands() {
    assert_eq!(SCHEMA_ATTRIBUTION, "atlas.attribution/1");
    assert_eq!(OPERATIONS.len(), 4);
    assert!(OPERATIONS
        .iter()
        .any(|(op, _, _)| *op == "attribution.influence"));
    assert!(OPERATIONS
        .iter()
        .any(|(op, _, _)| *op == "attribution.localize"));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("causal effect")));
}
