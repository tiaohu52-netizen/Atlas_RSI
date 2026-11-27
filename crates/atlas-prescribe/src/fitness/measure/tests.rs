use super::*;

fn support() -> SparseSupport {
    SparseSupport {
        k: 8,
        eps: 0.02,
        layers: 4,
        n_coords: 4 * 128,
        nonzero: 32,
        positive: 20,
        negative: 12,
        sparsity: 1.0 - 32.0 / (4.0 * 128.0),
    }
}

fn field(basis: Option<&str>) -> FieldMetrics {
    FieldMetrics {
        capacity_basis: basis.map(str::to_string),
        ..FieldMetrics::default()
    }
}

#[test]
fn ternary_arm_maps_to_support_operator() {
    let registry = OperatorRegistry::builtin();
    assert_eq!(
        resolve_arm(&registry, "ternary").unwrap().operator,
        "ternary.edit"
    );
    assert!(!resolve_arm(&registry, "ternary_rand")
        .unwrap_err()
        .is_empty());
}

#[test]
fn sparse_basis_requires_support_counts() {
    let error = check_sparse_support("ternary", &field(Some("hidden_sparse_ternary")), None)
        .unwrap_err();
    assert!(error.contains("没有 ternary 支撑读数"), "{error}");
    let error = check_sparse_support("ternary", &field(None), Some(&support())).unwrap_err();
    assert!(error.contains("capacity_basis 不是"), "{error}");
}

#[test]
fn sparse_support_counts_must_be_consistent() {
    assert!(check_sparse_support(
        "ternary",
        &field(Some("hidden_sparse_ternary")),
        Some(&support())
    )
    .is_ok());
    let mut broken = support();
    broken.negative = 11;
    let error = check_sparse_support(
        "ternary",
        &field(Some("hidden_sparse_ternary")),
        Some(&broken),
    )
    .unwrap_err();
    assert!(error.contains("nonzero 必须等于"), "{error}");
    let mut broken = support();
    broken.sparsity = 0.5;
    assert!(check_sparse_support(
        "ternary",
        &field(Some("hidden_sparse_ternary")),
        Some(&broken)
    )
    .is_err());
    let mut broken = support();
    broken.nonzero = 33;
    broken.positive = 21;
    assert!(check_sparse_support(
        "ternary",
        &field(Some("hidden_sparse_ternary")),
        Some(&broken)
    )
    .is_err());
}

#[test]
fn sparse_basis_cannot_claim_weight_capacity() {
    let mut metrics = field(Some("hidden_sparse_ternary"));
    metrics.capacity = Some(0.5);
    assert!(check_field_capacity("ternary", &metrics).is_err());
}
