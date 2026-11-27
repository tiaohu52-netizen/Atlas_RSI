use super::*;

fn tensor(id: &str, shape: Vec<u64>, bytes: Option<u64>, packing: [u64; 2], role: &str) -> BudgetTensor {
    BudgetTensor { id: id.into(), shape, dtype_bytes: bytes, logical_packing: packing, role: role.into(), route_key: None, route_gated: Some(false), block_shape: None }
}
fn request(tensors: Vec<BudgetTensor>) -> BudgetRequest {
    BudgetRequest { schema: crate::schema::SCHEMA_WEIGHT_BUDGET_REQUEST.into(), kind: "weight_budget_request".into(), tensors, pairing_rules: vec![], route_histogram: None }
}

#[test]
fn explicit_storage_logical_alignment_and_unknowns_are_preserved() {
    let mut a = tensor("weight", vec![2, 4], Some(2), [1, 2], "caller-role");
    a.block_shape = Some(vec![1, 2]);
    let out = analyze_tensor_budget(&request(vec![a, tensor("opaque", vec![3], None, [1, 1], "other")])).unwrap();
    assert_eq!(out.tensors[0].storage_numel, Some(8));
    assert_eq!(out.tensors[0].storage_bytes, Some(16));
    assert_eq!(out.tensors[0].logical_numel, [8, 16]);
    assert_eq!(out.tensors[0].block_aligned, Some(true));
    assert_eq!(out.storage_bytes, None);
    assert_eq!(out.logical_numel, [11, 19]);
    assert_eq!(out.route_gated_upper_bound, None);
    assert_eq!(out.route_status, "needs_route_evidence");
    assert_eq!(out.activated_expected, Some(15.0));
}

#[test]
fn route_evidence_pairing_and_top_k_bound_are_explicit() {
    let mut data = tensor("w", vec![4, 8], Some(2), [1, 1], "caller-data");
    data.route_key = Some("expert-a".into()); data.route_gated = Some(true);
    let mut scale = tensor("s", vec![4], Some(1), [1, 1], "caller-scale");
    scale.route_gated = Some(false);
    let mut req = request(vec![data, scale]);
    req.pairing_rules.push(PairingRule { tensor_id: "w".into(), paired_tensor_id: "s".into() });
    req.route_histogram = Some(RouteHistogram { counts: [("expert-a".into(), 3), ("expert-b".into(), 7)].into_iter().collect(), total: 10, top_k: 1 });
    let out = analyze_tensor_budget(&req).unwrap();
    assert_eq!(out.pairing_closure, vec!["s".to_string(), "w".to_string()]);
    assert_eq!(out.route_gated_upper_bound, Some(32));
    assert_eq!(out.activated_range, Some([4, 36]));
    assert_eq!(out.activated_expected, Some(13.6));
    assert_eq!(out.route_status, "ready");
}

#[test]
fn malformed_shapes_pairings_and_missing_route_never_become_zero_bounds() {
    let mut bad_shape = request(vec![tensor("bad", vec![2, 0], Some(1), [1, 1], "x")]);
    assert!(matches!(analyze_tensor_budget(&bad_shape), Err(BudgetError::InvalidShape { .. })));
    bad_shape = request(vec![tensor("w", vec![2], Some(1), [1, 1], "x")]);
    bad_shape.pairing_rules.push(PairingRule { tensor_id: "w".into(), paired_tensor_id: "absent".into() });
    assert_eq!(analyze_tensor_budget(&bad_shape), Err(BudgetError::InvalidPairing));
    let mut routed = tensor("expert", vec![9], Some(1), [1, 1], "explicit-role"); routed.route_gated = Some(true); routed.route_key = Some("e0".into());
    let out = analyze_tensor_budget(&request(vec![routed])).unwrap();
    assert_eq!(out.route_gated_upper_bound, None);
    assert_eq!(out.route_status, "needs_route_evidence");
    assert_eq!(out.activated_expected, None);
}
