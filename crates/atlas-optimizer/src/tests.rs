//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use serde_json::json;

use crate::optimizer::{
    evaluate_adam_precondition, evaluate_convergence_rate, evaluate_update_stability,
    AdamParams, CurvatureSpectrum,
};
use crate::{OptimizerError, SCHEMA_CONVERGENCE_RATE, SCHEMA_UPDATE_STABILITY};

fn spectrum() -> CurvatureSpectrum {
    CurvatureSpectrum {
        schema: crate::SCHEMA_CURVATURE_SPECTRUM.into(),
        lambdas: Some(vec![0.5, 1.0, 2.0]),
        bounds: None,
        recurrence_form: "heavy_ball".into(),
        eta: Some(0.5),
        beta: Some(0.25),
        adam: None,
        linearization_valid: Some(true),
    }
}

#[test]
fn stability_json_round_trip() {
    let stability = evaluate_update_stability(&spectrum()).expect("ready");
    let text = serde_json::to_string(&stability).expect("serialize");
    let back: crate::optimizer::UpdateStability = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, stability);
    assert_eq!(back.schema, SCHEMA_UPDATE_STABILITY);
}

#[test]
fn rate_json_round_trip() {
    let rate = evaluate_convergence_rate(&spectrum()).expect("ready");
    let text = serde_json::to_string(&rate).expect("serialize");
    let back: crate::optimizer::ConvergenceRate = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, rate);
    assert_eq!(back.schema, SCHEMA_CONVERGENCE_RATE);
}

#[test]
fn missing_beta_is_named_missing_not_zero() {
    // 曲率谱没声明 β（动量系数）时不得折成 0.0：与姊妹函数
    // evaluate_update_stability 同口径，必须具名缺失（beta_absent）。
    match evaluate_convergence_rate(&CurvatureSpectrum {
        beta: None,
        ..spectrum()
    }) {
        Err(OptimizerError::Missing(reason)) => {
            assert!(reason.contains("beta_absent"), "{reason}");
        }
        other => panic!("缺 β 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn missing_eta_is_missing_not_defaulted() {
    match evaluate_update_stability(&CurvatureSpectrum { eta: None, ..spectrum() }) {
        Err(OptimizerError::Missing(reason)) => {
            assert!(reason.contains("eta_absent"), "{reason}");
        }
        other => panic!("缺 η 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn singular_hessian_is_undetermined_but_keeps_partial() {
    match evaluate_convergence_rate(&CurvatureSpectrum {
        bounds: Some(crate::optimizer::CurvatureBounds { mu: 0.0, l: 2.0 }),
        lambdas: None,
        recurrence_form: "gd".into(),
        ..spectrum()
    }) {
        Err(OptimizerError::Undetermined(reason)) => {
            assert!(reason.contains("singular_H"), "{reason}");
        }
        other => panic!("μ ≤ 0 必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn non_quadratic_is_undetermined() {
    match evaluate_update_stability(&CurvatureSpectrum {
        linearization_valid: Some(false),
        ..spectrum()
    }) {
        Err(OptimizerError::Undetermined(reason)) => {
            assert!(reason.contains("non_quadratic"), "{reason}");
        }
        other => panic!("线性化不适用必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn adam_precondition_ready() {
    let precondition = evaluate_adam_precondition(&CurvatureSpectrum {
        recurrence_form: "adam_diag".into(),
        adam: Some(AdamParams {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }),
        ..spectrum()
    })
    .expect("ready");
    assert_eq!(precondition.status, "ready");
    assert_eq!(precondition.gain_curve.len(), 3);
    assert!(precondition.origin_stable.is_some());
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "schema": "atlas.curvature_spectrum/1",
        "lambdas": [0.5, 1.0, 2.0],
        "recurrence_form": "gd",
        "eta": 0.5,
        "beta": 0.0,
        "linearization_valid": true
    });
    let spectrum: CurvatureSpectrum = serde_json::from_value(value).expect("deserialize");
    let rate = evaluate_convergence_rate(&spectrum).expect("ready");
    assert!((rate.rate.unwrap() - 0.75).abs() < 1e-12);
}
