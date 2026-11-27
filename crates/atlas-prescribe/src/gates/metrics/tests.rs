use super::*;

#[test]
fn wilson_bounds_stay_in_unit_interval() {
    let [lo, hi] = wilson(0.5, 100);
    assert!(lo > 0.0 && hi < 1.0 && lo < 0.5 && hi > 0.5);
    let [lo0, hi0] = wilson(0.0, 0);
    assert_eq!((lo0, hi0), (0.0, 1.0));
}
