use super::*;

#[test]
fn point_arithmetic_stays_exact() {
    let seven = Interval::point(2.0).scale(3.0).shift(1.0);
    assert_eq!(seven, Interval::point(7.0));
    assert_eq!(
        Interval::point(10.0).sub(&Interval::point(4.0)),
        Interval::point(6.0)
    );
    assert_eq!(
        Interval::point(9.0).div(&Interval::point(3.0)),
        Interval::point(3.0)
    );
}

#[test]
fn interval_arithmetic_covers_the_true_range() {
    let low = Interval::new(0.0, 2.0);
    let high = Interval::new(4.0, 6.0);
    let sum = low.add(&high);
    assert!(sum.low <= 4.0 && sum.high >= 8.0);
    let difference = high.sub(&low);
    assert!(difference.low <= 2.0 && difference.high >= 6.0);
    let product = low.mul(&high);
    assert!(product.low <= 0.0 && product.high >= 12.0);
}

#[test]
fn empty_is_sticky_and_intersection_detects_disjoint() {
    let empty = Interval::empty();
    assert!(empty.is_empty());
    assert!(empty.add(&Interval::point(1.0)).is_empty());
    assert!(Interval::new(0.0, 1.0)
        .intersect(&Interval::new(2.0, 3.0))
        .is_empty());
    assert_eq!(
        Interval::new(1.0, 5.0).intersect(&Interval::new(3.0, 9.0)),
        Interval::new(3.0, 5.0)
    );
}

#[test]
fn division_across_zero_has_no_finite_bound() {
    let across = Interval::new(-1.0, 1.0);
    let quotient = Interval::point(1.0).div(&across);
    assert!(!quotient.is_bounded());
    let positive = Interval::point(2.0).div(&Interval::new(2.0, 4.0));
    assert!(positive.low <= 0.5 && positive.high >= 1.0);
}

#[test]
fn rounding_out_stays_one_ulp_wide() {
    let third = Interval::point(1.0).div(&Interval::point(3.0));
    // 1/3 的结果至少覆盖最近舍入值。
    assert!(third.low <= 1.0 / 3.0 && third.high >= 1.0 / 3.0);
    assert!(third.high - third.low <= 2.0 * f64::EPSILON);
}
