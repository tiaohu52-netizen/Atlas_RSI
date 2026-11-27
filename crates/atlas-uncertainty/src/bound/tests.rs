use super::*;

#[test]
fn outward_rounding_never_narrows() {
    let sum = Bound::point(0.1).add(&Bound::point(0.2));
    assert!(sum.low <= 0.1 + 0.2 && sum.high >= 0.1 + 0.2, "{sum:?}");
    assert!(sum.low < 0.1 + 0.2 && sum.high > 0.1 + 0.2, "应至少外扩 1 ulp：{sum:?}");
}

#[test]
fn division_by_interval_crossing_zero_is_empty() {
    let result = Bound::point(1.0).mul_div(&Bound::new(-1.0, 1.0));
    assert!(result.is_empty());
}

#[test]
fn empty_propagates_instead_of_collapsing() {
    let empty = Bound::new(2.0, 1.0);
    assert!(empty.is_empty());
    assert!(empty.add(&Bound::point(1.0)).is_empty());
}
