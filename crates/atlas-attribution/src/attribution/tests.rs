use super::*;

#[test]
fn request_and_reading_round_trip_through_serde() {
    let request = AttributionRequest {
        model_ref: Some("model://test".into()),
        g_train: Some(vec![3.0]),
        g_test: Some(vec![4.0]),
        hessian: Some(vec![vec![2.0]]),
        damping: Some(0.0),
        ..empty_request()
    };
    let json = serde_json::to_value(&request).unwrap();
    let back: AttributionRequest = serde_json::from_value(json).unwrap();
    assert_eq!(back, request);

    let reading = evaluate_influence(&request).unwrap();
    let json = serde_json::to_value(&reading).unwrap();
    let back: AttributionReading = serde_json::from_value(json).unwrap();
    assert_eq!(back, reading);
}

#[test]
fn influence_reading_keeps_the_first_order_boundary() {
    let request = AttributionRequest {
        g_train: Some(vec![3.0]),
        g_test: Some(vec![4.0]),
        hessian: Some(vec![vec![2.0]]),
        damping: Some(0.0),
        ..empty_request()
    };
    let reading = evaluate_influence(&request).unwrap();
    assert_eq!(reading.quantity, "influence_up");
    assert_eq!(reading.value, Some(Payload::Scalar(-6.0)));
    // 诚实边界：参照（精确 LOO）缺失，近似误差无界 ⇒ undetermined。
    assert_eq!(reading.reference, Reference::Missing);
    assert_eq!(reading.uncertainty, Uncertainty::Undetermined);
    assert_eq!(reading.status, Status::Ready);
}

#[test]
fn ig_reading_has_closed_form_completeness_reference() {
    let request = AttributionRequest {
        h: Some(vec![2.0, 3.0]),
        baseline: Some(vec![0.0, 0.0]),
        steps: Some(7),
        margin_weights: Some(vec![5.0, -1.0]),
        ..empty_request()
    };
    let reading = evaluate_integrated_gradients(&request).unwrap();
    match reading.value {
        Some(Payload::Vector(values)) => {
            assert!((values[0] - 10.0).abs() <= 1e-15);
            assert!((values[1] + 3.0).abs() <= 1e-15);
        }
        other => panic!("应为向量，得到 {other:?}"),
    }
    assert_eq!(reading.reference, Reference::ClosedForm(7.0));
    assert_eq!(reading.uncertainty, Uncertainty::Exact);
}

#[test]
fn localize_reading_reports_redundancy_not_a_unique_location() {
    let request = AttributionRequest {
        top_attr_units: Some(vec![0, 1]),
        single_effects: Some(vec![-1.0, -1.0]),
        joint_effect: Some(-2.0),
        m0: Some(2.0),
        necessity_frac: Some(0.75),
        ..empty_request()
    };
    let reading = evaluate_localize(&request).unwrap();
    assert_eq!(
        reading.value,
        Some(Payload::Verdict("redundant_or_distributed".into()))
    );
}

#[test]
fn localize_without_ablation_backend_is_needs_backend() {
    let request = AttributionRequest {
        has_activations: Some(true),
        has_gradients: Some(true),
        has_ablation: Some(false),
        ..empty_request()
    };
    match evaluate_localize(&request) {
        Err(AttributionError::NeedsBackend(reason)) => {
            assert!(reason.contains("ablation"), "{reason}");
        }
        other => panic!("应为 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn missing_fields_are_missing_not_zero() {
    let request = empty_request();
    match evaluate_influence(&request) {
        Err(AttributionError::Missing(reason)) => assert!(reason.contains("g_train"), "{reason}"),
        other => panic!("应为 Missing，得到 {other:?}"),
    }
}

fn empty_request() -> AttributionRequest {
    AttributionRequest {
        model_ref: None,
        checkpoint_ref: None,
        g_train: None,
        g_test: None,
        g: None,
        hessian: None,
        damping: None,
        h: None,
        baseline: None,
        steps: None,
        margin_weights: None,
        top_attr_units: None,
        single_effects: None,
        joint_effect: None,
        m0: None,
        necessity_frac: None,
        has_activations: None,
        has_gradients: None,
        has_ablation: None,
        provenance: None,
    }
}
