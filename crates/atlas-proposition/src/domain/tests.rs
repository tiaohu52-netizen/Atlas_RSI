use super::*;

fn domain(family: &str, axes: &[(&str, &[&str])]) -> Domain {
    Domain {
        family: family.into(),
        axes: axes
            .iter()
            .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
            .collect(),
    }
}

#[test]
fn identical_domains_cover() {
    let d = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    assert!(domain_covers(&d, &d));
}

#[test]
fn unrestricted_outer_covers_restricted_inner() {
    let outer = domain("dense", &[]);
    let inner = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    assert!(domain_covers(&outer, &inner));
}

#[test]
fn restricted_outer_does_not_cover_unrestricted_inner() {
    let outer = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let inner = domain("dense", &[]);
    assert!(!domain_covers(&outer, &inner));
}

#[test]
fn superset_axis_values_cover() {
    let outer = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let inner = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    assert!(domain_covers(&outer, &inner));
    assert!(!domain_covers(&inner, &outer));
}

#[test]
fn disjoint_axis_values_do_not_cover() {
    let outer = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let inner = domain("dense", &[("norm_kind", &["layernorm"])]);
    assert!(!domain_covers(&outer, &inner));
}

#[test]
fn different_family_never_covers() {
    let outer = domain("dense", &[]);
    let inner = domain("moe", &[]);
    assert!(!domain_covers(&outer, &inner));
}

#[test]
fn outer_restricted_axis_absent_in_inner_does_not_cover() {
    let outer = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let inner = domain("dense", &[("activation", &["gelu"])]);
    assert!(!domain_covers(&outer, &inner));
}

#[test]
fn empty_axis_values_mean_unrestricted() {
    let outer = domain("dense", &[("norm_kind", &[])]);
    let inner = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    assert!(domain_covers(&outer, &inner));
}

#[test]
fn intersect_restricts_to_common_values() {
    let a = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"])]);
    let b = domain("dense", &[("norm_kind", &["layernorm", "none"])]);
    let inter = domain_intersect(&a, &b).expect("compatible");
    assert_eq!(inter.axes["norm_kind"], vec!["layernorm".to_string()]);
}

#[test]
fn intersect_with_unrestricted_keeps_restriction() {
    let a = domain("dense", &[]);
    let b = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let inter = domain_intersect(&a, &b).expect("compatible");
    assert_eq!(inter.axes["norm_kind"], vec!["rmsnorm".to_string()]);
}

#[test]
fn intersect_disjoint_axis_is_empty_domain() {
    let a = domain("dense", &[("norm_kind", &["rmsnorm"])]);
    let b = domain("dense", &[("norm_kind", &["layernorm"])]);
    assert!(domain_intersect(&a, &b).is_none());
}

#[test]
fn intersect_different_family_is_none() {
    let a = domain("dense", &[]);
    let b = domain("moe", &[]);
    assert!(domain_intersect(&a, &b).is_none());
}

#[test]
fn intersect_is_subset_of_both() {
    let a = domain("dense", &[("norm_kind", &["rmsnorm", "layernorm"]), ("activation", &["gelu"])]);
    let b = domain("dense", &[("norm_kind", &["layernorm"]), ("activation", &["gelu", "silu"])]);
    let inter = domain_intersect(&a, &b).expect("compatible");
    assert!(domain_covers(&a, &inter));
    assert!(domain_covers(&b, &inter));
}