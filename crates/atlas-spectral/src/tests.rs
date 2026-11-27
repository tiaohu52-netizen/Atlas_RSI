//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use serde_json::json;

use crate::deviation::{Calibration, DeviationRequest, Statistic};
use crate::reference::{evaluate_reference, ReferenceRequest};
use crate::{SpectralError, ESTIMATOR_ANALYTIC_NULL_MODEL};

fn request() -> ReferenceRequest {
    ReferenceRequest {
        gamma: Some(0.5),
        sigma2: Some(1.0),
        population_spectrum: Some(json!({"kind": "delta", "mass": 1.0})),
        moment_decl: Some(json!({"mu4": 3.0, "variance_finite": true})),
        normalization: Some("trace_over_p".into()),
        n: Some(256),
        p: Some(128),
    }
}

#[test]
fn reference_json_round_trip() {
    let reference = evaluate_reference(&request()).expect("ready");
    let text = serde_json::to_string(&reference).expect("serialize");
    let back: crate::reference::SpectralReference =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, reference);
    assert_eq!(back.schema, crate::SCHEMA_SPECTRAL_REFERENCE);
}

#[test]
fn deviation_json_round_trip() {
    let reference = evaluate_reference(&request()).expect("ready");
    let deviation = crate::deviation::evaluate_deviation(&DeviationRequest {
        reference: Some(reference),
        observation: Some(vec![0.2, 0.5, 1.0, 2.5]),
        statistic: Some(Statistic::Ks),
        null_calibration: Some(Calibration {
            null_ks: vec![0.05, 0.06, 0.07],
            null_m2: vec![],
            spike: vec![],
        }),
        alpha: Some(0.05),
    })
    .expect("ready");
    let text = serde_json::to_string(&deviation).expect("serialize");
    let back: crate::deviation::SpectralDeviation =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, deviation);
    assert_eq!(back.schema, crate::SCHEMA_SPECTRAL_DEVIATION);
}

#[test]
fn estimator_name_is_registered_and_distinct_from_empirical() {
    assert_eq!(ESTIMATOR_ANALYTIC_NULL_MODEL, "analytic_null_model");
    assert_ne!(ESTIMATOR_ANALYTIC_NULL_MODEL, "empirical_null_model");
}

#[test]
fn missing_gamma_is_missing_not_defaulted() {
    let reference = evaluate_reference(&ReferenceRequest {
        gamma: None,
        sigma2: Some(1.0),
        ..request()
    });
    match reference {
        Err(SpectralError::Missing(reason)) => {
            assert!(reason.contains("gamma_absent"), "{reason}");
        }
        other => panic!("缺 gamma 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn non_delta_population_spectrum_is_undetermined() {
    let reference = evaluate_reference(&ReferenceRequest {
        population_spectrum: Some(json!({"kind": "marchenko_pastur", "gamma": 0.5})),
        ..request()
    });
    match reference {
        Err(SpectralError::Undetermined(reason)) => {
            assert!(reason.contains("population_spectrum_not_delta"), "{reason}");
        }
        other => panic!("非 delta 的 H 必须产出 Undetermined，得到 {other:?}"),
    }
}
