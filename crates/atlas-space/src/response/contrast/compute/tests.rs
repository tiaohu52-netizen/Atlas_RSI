use super::*;

#[test]
fn missing_scale_does_not_turn_b_into_a_residual() {
    let mut a = BTreeMap::new();
    a.insert(1.0f64.to_bits(), 0.0);
    let mut b = BTreeMap::new();
    b.insert(1.0f64.to_bits(), 2.0);

    let points = contrast_points(&[1.0], &a, &b, None);
    assert_eq!(points[0].residual, None);
    assert_eq!(points[0].ratio, None);

    let points = contrast_points(&[1.0], &a, &b, Some(0.5));
    assert_eq!(points[0].residual, Some(2.0));
}
