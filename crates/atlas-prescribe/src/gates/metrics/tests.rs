use super::*;

#[test]
fn wilson_bounds_stay_in_unit_interval() {
    let [lo, hi] = wilson(0.5, 100);
    assert!(lo > 0.0 && hi < 1.0 && lo < 0.5 && hi > 0.5);
    let [lo0, hi0] = wilson(0.0, 0);
    assert_eq!((lo0, hi0), (0.0, 1.0));
}

#[test]
fn probe_two_implementations_agree() {
    for (successes, n) in [(50u64, 100u64), (0, 10), (10, 10), (37, 100)] {
        let p = successes as f64 / n as f64;
        let [lo, hi] = wilson(p, n);
        let (_, flo, fhi) = atlas_foundry::calibration::wilson_interval(
            successes, n, 1.644_853_626_951_472_2);
        assert_eq!((lo, hi), (flo, fhi));
    }
}

#[test]
fn wilson_has_a_single_algebraic_source() {
    let source = include_str!("../metrics.rs");
    assert!(
        source.contains("atlas_foundry::calibration::wilson_bounds"),
        "Wilson 区间必须委托 atlas-foundry 的数值核，本 crate 不再写第二份代数"
    );
    assert!(
        !source.contains("let half = z * ((p * (1.0 - p) / n) + z * z / (4.0 * n * n)).sqrt();"),
        "本 crate 不应保留第二份 Wilson 代数"
    );
}
