use super::*;
use crate::schema::{CapabilitySlot, Estimate, Provenance};

fn nll(scope: &str, value: f64) -> LedgerEntry {
    LedgerEntry::new(
        CapabilitySlot::new("Bonsai2", "nll", scope).with_unit("nat/token"),
        value,
    )
    .with_provenance(Provenance::new("m1_anchor.json", scope))
}

fn delta(scope: &str, value: f64) -> LedgerEntry {
    LedgerEntry::new(
        CapabilitySlot::new("Bonsai2", "module_delta_nll", scope).with_unit("nat/token"),
        value,
    )
    .with_estimate(Estimate::new(Some(0.001), Some(3072)))
    .with_provenance(Provenance::new("m1_per_module.jsonl", scope))
}

#[test]
fn real_m1_numbers_reconstruct_the_documented_deltas() {
    let a0 = nll("A0_base", 7.169342041015625);
    let a1 = nll("A1_ext_a48", 2.9865543842315674);
    let a2 = nll("A2_merge_equiv", 2.9292287826538086);
    let a4 = nll("A4_requant_r", 6.102663516998291);

    let a4_minus_a2 = delta_nll(&a2, &a4).unwrap();
    assert!((a4_minus_a2.delta - 3.1734347343444824).abs() < 1e-12);
    let a2_minus_a1 = delta_nll(&a1, &a2).unwrap();
    assert!((a2_minus_a1.delta - (-0.05732560157775879)).abs() < 1e-12);
    let a4_minus_a0 = delta_nll(&a0, &a4).unwrap();
    assert!((a4_minus_a0.delta - (-1.066678524017334)).abs() < 1e-12);

    let rec = recovery(&a0, &a2, &a4).unwrap();
    assert!((rec.merge_gain - (-4.240113258361816)).abs() < 1e-12);
    assert!((rec.net_gain - (-1.066678524017334)).abs() < 1e-12);
    let retained = rec.retained_fraction.unwrap();
    assert!((retained - 0.2515684).abs() < 1e-6);
}

#[test]
fn module_map_summary_matches_hand_computed_values() {
    let entries = vec![
        delta("m1", 0.5),
        delta("m2", 0.3),
        delta("m3", 0.1),
        delta("m4", -0.05),
        delta("m5", 0.01),
    ];
    let summary = summarize_module_map(&entries, 3.0, 2).unwrap();
    assert_eq!(summary.count, 5);
    assert!((summary.sum_delta - 0.86).abs() < 1e-12);
    assert!((summary.sum_abs - 0.96).abs() < 1e-12);
    assert_eq!(summary.top_k, 2);
    let share = summary.top_k_abs_share.unwrap();
    assert!((share - 0.8 / 0.96).abs() < 1e-12);
    assert!((summary.additivity.unwrap() - 0.86 / 3.0).abs() < 1e-12);
    assert!((summary.superadditivity.unwrap() - 3.0 / 0.86).abs() < 1e-12);
}

#[test]
fn module_map_ignores_other_axes_and_reports_empty() {
    let entries = vec![nll("A0_base", 7.0), nll("A2", 3.0)];
    assert_eq!(
        summarize_module_map(&entries, 4.0, 20),
        Err(LedgerError::EmptyModuleMap)
    );
}

#[test]
fn comparing_non_nll_entries_is_refused() {
    let other = LedgerEntry::new(CapabilitySlot::new("m", "kld", "IQ2_S"), 0.15);
    assert!(delta_nll(&other, &other).is_err());
    assert!(recovery(&other, &other, &other).is_err());
}

#[test]
fn zero_denominators_leave_ratios_absent() {
    let base_zero = nll("base", 0.0);
    let merged = nll("merged", 0.0);
    let requantized = nll("requantized", 1.0);
    let rec = recovery(&base_zero, &merged, &requantized).unwrap();
    assert_eq!(rec.retained_fraction, None);

    let entries = vec![delta("m", 0.0)];
    let summary = summarize_module_map(&entries, 1.0, 1).unwrap();
    assert_eq!(summary.top_k_abs_share, None);
    assert_eq!(summary.superadditivity, None);
    assert_eq!(summary.additivity, Some(0.0));
}
