use super::*;
fn request(weights: Vec<f64>, rows: usize, cols: usize) -> PruningRequest {
    PruningRequest { schema: crate::schema::SCHEMA_WEIGHT_PRUNING_REQUEST.into(), kind: "weight_pruning_request".into(), weights, rows, cols, activations: None, gradients: None, scope: PruningScope::Global, target_sparsity: 0.5 }
}
#[test]
fn closed_form_storage_and_scores_and_missing_evidence() {
    let mut req = request(vec![0.0, 2.0, 4.0, 6.0], 2, 2);
    req.activations = Some(vec![3.0, 5.0]); req.gradients = Some(vec![1.0; 4]);
    let out = analyze_pruning(&req).unwrap();
    assert_eq!(out.storage_metrics[0].value, Some(0.25));
    assert_eq!(out.storage_metrics[3].value, Some(144.0 / 56.0));
    assert_eq!(out.candidates[0].index, 0);
    assert_eq!(out.candidates[0].scores[1].value, Some(0.0));
    assert_eq!(out.candidates[1].scores[3].value, Some(4.0));
    let missing = analyze_pruning(&request(vec![1.0, 2.0], 1, 2)).unwrap();
    assert_eq!(missing.wanda_status, "needs_activations");
    assert_eq!(missing.movement_status, "needs_gradients");
    assert_eq!(missing.candidates[0].scores[1].value, None);
}
#[test]
fn invalid_numeric_and_shape_inputs_are_explicit() {
    assert_eq!(analyze_pruning(&request(vec![f64::NAN], 1, 1)), Err(PruningError::NonFinite));
    assert_eq!(analyze_pruning(&request(vec![1.0], 2, 2)), Err(PruningError::ShapeMismatch));
}
