use super::*;

fn request(codes: Vec<i64>, original: Option<Vec<f64>>) -> QuantizationRequest {
    QuantizationRequest {
        schema: crate::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST.into(),
        kind: "weight_quantization_request".into(),
        codes,
        scale: 0.5,
        zero_point: 0,
        code_min: -4,
        code_max: 4,
        rounding: RoundingMode::TiesToEven,
        original,
    }
}

#[test]
fn dequantizes_and_reports_actual_errors_and_half_step_bound() {
    let out = analyze_quantized_codes(&request(vec![-2, 1], Some(vec![-0.9, 0.6]))).unwrap();
    assert_eq!(out.elements.iter().map(|e| e.dequantized).collect::<Vec<_>>(), vec![-1.0, 0.5]);
    assert!((out.elements[0].actual_error.unwrap() + 0.1).abs() < 1e-12);
    assert!((out.elements[1].actual_absolute_error.unwrap() - 0.1).abs() < 1e-12);
    assert_eq!(out.elements[0].error_bound, Some(0.25));
    assert_eq!(out.error_bound, Some(0.25));
    assert!((out.actual_max_absolute_error.unwrap() - 0.1).abs() < 1e-12);
    assert_eq!(out.error_bound_status, "finite");
}

#[test]
fn missing_original_never_turns_bound_into_actual_error() {
    let out = analyze_quantized_codes(&request(vec![1], None)).unwrap();
    assert_eq!(out.elements[0].actual_error, None);
    assert_eq!(out.elements[0].actual_absolute_error, None);
    assert_eq!(out.actual_max_absolute_error, None);
    assert_eq!(out.error_bound, Some(0.25));
    assert_eq!(out.error_bound_status, "finite");
    assert_eq!(out.actual_error_status, "actual_unavailable");
}

#[test]
fn saturation_edge_makes_overall_bound_incomplete_and_unbounded() {
    let out = analyze_quantized_codes(&request(vec![0, 4], Some(vec![0.1, 4.0]))).unwrap();
    assert_eq!(out.elements[0].error_bound, Some(0.25));
    assert_eq!(out.elements[1].error_bound, None);
    assert_eq!(out.elements[1].error_bound_status, "incomplete_unbounded");
    assert_eq!(out.error_bound, None);
    assert_eq!(out.error_bound_status, "incomplete_unbounded");
    assert!((out.actual_max_absolute_error.unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn ties_to_even_rounding_contract_is_explicit_and_serializable() {
    let req = request(vec![0], None);
    let json = serde_json::to_value(&req).unwrap();
    assert_eq!(json["rounding"], "ties_to_even");
    let decoded: QuantizationRequest = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.rounding, RoundingMode::TiesToEven);
}

#[test]
fn rejects_invalid_request_without_filling_missing_values() {
    let mut req = request(vec![0], Some(vec![]));
    assert_eq!(analyze_quantized_codes(&req), Err(QuantizationError::InvalidOriginal));
    req.original = None;
    req.scale = 0.0;
    assert_eq!(analyze_quantized_codes(&req), Err(QuantizationError::InvalidParameters));
}
