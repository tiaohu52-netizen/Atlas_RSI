//! X10 接入测试：闭式参照全部手算（saliency 范数、IG 完备性、occlusion 单点移除、
//! Shapley 加性/效率），独立于被测实现；并验证 Request/Reading 的 serde 与诚实边界。

use serde_json::json;

use crate::input_attribution::*;
use crate::{
    NON_AUTHORITIES, OPERATIONS, SCHEMA_INPUT_ATTRIBUTION, SCHEMA_INPUT_ATTRIBUTION_REQUEST,
};

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

fn empty_request() -> InputAttributionRequest {
    serde_json::from_value(json!({})).expect("empty request")
}

#[test]
fn saliency_is_the_norm_of_each_position_gradient() {
    let g = vec![vec![3.0, 4.0], vec![0.0, 2.0]];
    assert_eq!(saliency(&g).unwrap(), vec![5.0, 2.0]);
}

#[test]
fn ig_completeness_on_an_additive_readout() {
    let actual = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let baseline = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let phi = integrated_gradients(&actual, &baseline, 4, |p| {
        p.iter().map(|_| vec![1.0, 1.0]).collect()
    })
    .unwrap();
    approx(phi[0], 3.0, 1e-12);
    approx(phi[1], 7.0, 1e-12);
    approx(phi.iter().sum::<f64>(), 10.0, 1e-12);
}

#[test]
fn occlusion_on_an_additive_readout_matches_single_removal() {
    let actual = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let baseline = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let out = occlusion(&actual, &baseline, |x| x.iter().flatten().sum()).unwrap();
    approx(out[0], 3.0, 1e-12);
    approx(out[1], 7.0, 1e-12);
}

#[test]
fn exact_shapley_recovers_additive_weights() {
    let weights = [1.0, 2.0, 3.0];
    let phi = exact_shapley(3, |keep| {
        keep.iter()
            .zip(weights)
            .filter(|(k, _)| **k)
            .map(|(_, w)| w)
            .sum()
    })
    .unwrap();
    for i in 0..3 {
        approx(phi[i], weights[i], 1e-12);
    }
    approx(shapley_efficiency(&phi, 6.0, 0.0).unwrap(), 0.0, 1e-12);
}

#[test]
fn shapley_efficiency_holds_for_a_nonlinear_coalition_value() {
    let phi = exact_shapley(3, |keep| {
        let k = keep.iter().filter(|x| **x).count() as f64;
        k * k
    })
    .unwrap();
    approx(shapley_efficiency(&phi, 9.0, 0.0).unwrap(), 0.0, 1e-12);
}

#[test]
fn invalid_shapley_size_is_an_error() {
    assert!(exact_shapley(0, |_| 0.0).is_err());
}

#[test]
fn top_k_uses_scores_and_rejects_bad_k() {
    assert_eq!(top_k(&[0.1, 0.9, 0.3], 2).unwrap(), vec![1, 2]);
    assert!(top_k(&[1.0], 2).is_err());
}

#[test]
fn missing_readout_witness_is_not_ready() {
    match attribution_status(true, true, false) {
        Status::NeedsBackend {
            missing, already_computed, ..
        } => {
            assert!(missing.contains("witness"));
            assert!(already_computed.contains("saliency"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn contract_is_read_only_and_baseline_aware() {
    assert_eq!(SCHEMA_INPUT_ATTRIBUTION, "atlas.input_attribution/1");
    assert_eq!(SCHEMA_INPUT_ATTRIBUTION_REQUEST, "atlas.input_attribution_request/1");
    assert_eq!(OPERATIONS.len(), 4);
    assert!(OPERATIONS.contains(&(
        "input_attribution.saliency",
        SCHEMA_INPUT_ATTRIBUTION_REQUEST,
        SCHEMA_INPUT_ATTRIBUTION
    )));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("baseline")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("causal")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("merge")));
}

#[test]
fn request_and_reading_round_trip_through_serde() {
    let request = InputAttributionRequest {
        model_ref: Some("model://test".into()),
        tokenization: Some("bpe:cl100k_base".into()),
        input: Some(vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
        baseline: Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]]),
        margin_weights: Some(vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        steps: Some(4),
        unit: Some("logit".into()),
        ..empty_request()
    };
    let json = serde_json::to_value(&request).unwrap();
    let back: InputAttributionRequest = serde_json::from_value(json).unwrap();
    assert_eq!(back, request);

    let reading = evaluate_integrated_gradients(&request).unwrap();
    let json = serde_json::to_value(&reading).unwrap();
    let back: InputAttributionReading = serde_json::from_value(json).unwrap();
    assert_eq!(back, reading);
}

#[test]
fn evaluate_saliency_matches_norm() {
    let request = InputAttributionRequest {
        gradients: Some(vec![vec![3.0, 4.0], vec![0.0, 2.0]]),
        ..empty_request()
    };
    let reading = evaluate_saliency(&request).unwrap();
    assert_eq!(reading.quantity, "saliency");
    assert_eq!(reading.value, Some(Payload::Vector(vec![5.0, 2.0])));
    assert_eq!(reading.reference, Reference::Missing);
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.unit, "attribution_score");
}

#[test]
fn evaluate_integrated_gradients_has_closed_form_completeness() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
        baseline: Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]]),
        steps: Some(4),
        margin_weights: Some(vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        ..empty_request()
    };
    let reading = evaluate_integrated_gradients(&request).unwrap();
    match reading.value {
        Some(Payload::Vector(values)) => {
            approx(values[0], 3.0, 1e-12);
            approx(values[1], 7.0, 1e-12);
        }
        other => panic!("应为向量，得到 {other:?}"),
    }
    assert_eq!(reading.reference, Reference::ClosedForm(10.0));
    assert_eq!(reading.uncertainty, Uncertainty::Exact);
}

#[test]
fn evaluate_occlusion_matches_single_removal() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
        baseline: Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]]),
        margin_weights: Some(vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        ..empty_request()
    };
    let reading = evaluate_occlusion(&request).unwrap();
    match reading.value {
        Some(Payload::Vector(values)) => {
            approx(values[0], 3.0, 1e-12);
            approx(values[1], 7.0, 1e-12);
        }
        other => panic!("应为向量，得到 {other:?}"),
    }
    assert_eq!(reading.reference, Reference::Baseline(0.0));
}

#[test]
fn evaluate_exact_shapley_recovers_declared_weights() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0], vec![1.0], vec![1.0]]),
        margin_weights: Some(vec![vec![1.0], vec![2.0], vec![3.0]]),
        ..empty_request()
    };
    let reading = evaluate_shapley(&request).unwrap();
    match reading.value {
        Some(Payload::Vector(values)) => {
            approx(values[0], 1.0, 1e-12);
            approx(values[1], 2.0, 1e-12);
            approx(values[2], 3.0, 1e-12);
        }
        other => panic!("应为向量，得到 {other:?}"),
    }
    assert_eq!(reading.reference, Reference::EmptyCoalition(0.0));
}

#[test]
fn monte_carlo_shapley_is_undetermined_not_exact() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0]]),
        margin_weights: Some(vec![vec![1.0]]),
        shapley_mode: Some("monte_carlo".into()),
        draws: Some(100),
        seed: Some(20261108),
        ..empty_request()
    };
    match evaluate_shapley(&request) {
        Err(InputAttributionError::Undetermined(reason)) => {
            assert!(reason.contains("monte_carlo_shapley_not_implemented"), "{reason}");
        }
        other => panic!("应为 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn exact_shapley_beyond_budget_is_undetermined() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0]; 21]),
        margin_weights: Some(vec![vec![1.0]; 21]),
        coalition_budget: Some(100),
        ..empty_request()
    };
    match evaluate_shapley(&request) {
        Err(InputAttributionError::Undetermined(reason)) => {
            assert!(reason.contains("exact_shapley_budget_exceeded"), "{reason}");
        }
        other => panic!("应为 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn missing_declared_field_is_missing_not_zero() {
    match evaluate_saliency(&empty_request()) {
        Err(InputAttributionError::Missing(reason)) => assert!(reason.contains("gradients"), "{reason}"),
        other => panic!("应为 Missing，得到 {other:?}"),
    }
}

#[test]
fn absent_value_witness_is_needs_backend() {
    let request = InputAttributionRequest {
        input: Some(vec![vec![1.0]]),
        margin_weights: Some(vec![vec![1.0]]),
        has_value_witness: Some(false),
        ..empty_request()
    };
    match evaluate_occlusion(&request) {
        Err(InputAttributionError::NeedsBackend(reason)) => {
            assert!(reason.contains("readout_witness_absent"), "{reason}");
        }
        other => panic!("应为 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn cross_estimator_rank_note_is_reported() {
    let request = InputAttributionRequest {
        gradients: Some(vec![vec![3.0, 4.0], vec![0.0, 2.0]]),
        ..empty_request()
    };
    let reading = evaluate_saliency(&request).unwrap();
    let note = reading.provenance["cross_estimator_rank_note"]
        .as_str()
        .expect("rank note");
    assert!(note.contains("rankings may disagree"), "{note}");
    assert_eq!(
        reading.provenance["estimator"].as_str(),
        Some("saliency_l2_gradient_norm")
    );
}

#[test]
fn non_authorities_are_declared_honestly() {
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("unique causal mechanism")));
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("baseline dependence")));
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("model intervention")));
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("coalition budget")));
    assert!(NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("one estimator or one ranking")));
}
