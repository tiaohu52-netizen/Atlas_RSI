use super::*;

fn base() -> BaseHidden {
    BaseHidden {
        n_positions: 16,
        n_layers: 3,
        mid_layers: vec![1],
    }
}

fn arm() -> ArmHidden {
    ArmHidden {
        layers: vec![0, 1, 2],
        cka: vec![1.0, 0.99, 0.98],
        rel_drift: vec![0.0, 0.10, 0.20],
        cos_drift: vec![1.0, 0.995, 0.985],
        slice_rel_drift: BTreeMap::from([
            ("__overall__".to_string(), 0.10),
            ("head/entry".to_string(), 0.08),
            ("tail/body".to_string(), 0.12),
        ]),
        signed_slice: BTreeMap::from([
            ("__overall__".to_string(), 0.05),
            ("tail/body".to_string(), 0.02),
        ]),
        fisher_slice: BTreeMap::from([("tail/body".to_string(), 0.30)]),
        n_positions: 16,
        mid_layers: vec![1],
    }
}

#[test]
fn aggregates_mid_band_and_last_layer() {
    let grad = BaseGrad {
        fisher_norm: Some(0.3),
    };
    let drift = collect_drift(Some(&base()), Some(&grad), Some(&arm()))
        .unwrap()
        .expect("drift");
    assert!((drift.rel_drift_mid - 0.10).abs() < 1e-12);
    assert!((drift.rel_drift_last - 0.20).abs() < 1e-12);
    assert!((drift.cka_mid - 0.99).abs() < 1e-12);
    assert!((drift.cka_last - 0.98).abs() < 1e-12);
    assert!((drift.cos_drift_mid - 0.995).abs() < 1e-12);
    assert!((drift.tail_head_ratio.unwrap() - 1.5).abs() < 1e-12);
    assert_eq!(drift.signed_overall, Some(0.05));
    assert_eq!(drift.fisher_tail_body, Some(0.30));
    assert_eq!(drift.reference.n_positions, 16);
    assert_eq!(drift.reference.n_layers, 3);
    assert_eq!(drift.reference.mid_layers, vec![1]);
    assert_eq!(drift.reference.base_fisher_norm, Some(0.3));
}

#[test]
fn absent_hidden_is_missing_not_error() {
    assert!(collect_drift(None, None, None).unwrap().is_none());
    assert!(collect_drift(Some(&base()), None, None).unwrap().is_none());
}

#[test]
fn arm_without_base_is_rejected() {
    assert!(collect_drift(None, None, Some(&arm())).is_err());
}

#[test]
fn position_mismatch_is_rejected() {
    let mut b = base();
    b.n_positions = 15;
    assert!(collect_drift(Some(&b), None, Some(&arm())).is_err());
}

#[test]
fn layer_count_mismatch_is_rejected() {
    let mut a = arm();
    a.layers.pop();
    assert!(collect_drift(Some(&base()), None, Some(&a)).is_err());
}

#[test]
fn signed_without_base_grad_is_rejected() {
    assert!(collect_drift(Some(&base()), None, Some(&arm())).is_err());
}

#[test]
fn overall_slice_must_match_layer_aggregate() {
    let mut a = arm();
    a.slice_rel_drift.insert("__overall__".to_string(), 0.2);
    let grad = BaseGrad {
        fisher_norm: Some(0.3),
    };
    assert!(collect_drift(Some(&base()), Some(&grad), Some(&a)).is_err());
}

#[test]
fn out_of_range_cka_is_rejected() {
    let mut a = arm();
    a.cka[1] = 5_950_441.7;
    let grad = BaseGrad {
        fisher_norm: Some(0.3),
    };
    let error = collect_drift(Some(&base()), Some(&grad), Some(&a)).expect_err("reject");
    assert!(error.contains("cka"), "{error}");
}

#[test]
fn negative_relative_drift_is_rejected() {
    let mut a = arm();
    a.rel_drift[1] = -0.01;
    let grad = BaseGrad {
        fisher_norm: Some(0.3),
    };
    assert!(collect_drift(Some(&base()), Some(&grad), Some(&a)).is_err());
}

#[test]
fn out_of_range_cosine_is_rejected() {
    let mut a = arm();
    a.cos_drift[2] = 1.2;
    let grad = BaseGrad {
        fisher_norm: Some(0.3),
    };
    assert!(collect_drift(Some(&base()), Some(&grad), Some(&a)).is_err());
}
