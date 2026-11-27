//! Macro unit trajectory tests: per-unit series, never a total score.

use atlas_core::identity::ValueIdentity;
use atlas_core::{Scope, Unit};
use atlas_process::{
    unit_trajectory, TrajectoryObservation, UnitResponse, UnitResult, UnitTrajectoryRequest,
    SCHEMA_UNIT_TRAJECTORY_REQUEST, SCHEMA_UNIT_RESULT,
};
use serde_json::Map;

fn result(unit_id: &str, value: f64, status: &str) -> UnitResult {
    UnitResult {
        schema: SCHEMA_UNIT_RESULT.into(),
        unit_id: unit_id.into(),
        status: status.into(),
        identity: ValueIdentity {
            quantity: Some("activation.mean".into()),
            pathway: "function".into(),
            scope: Scope::NotApplicable,
            unit: Unit::from_name("dimensionless"),
            estimator: "mean".into(),
            model: None,
            corpus: None,
            condition: Some("prompt".into()),
            variable: None,
            task: None,
            frame: None,
        },
        region: vec!["o0".into()],
        history_window: None,
        response: (status == "ok").then(|| UnitResponse {
            value,
            reference: 0.0,
            uncertainty: None,
            provenance: Map::new(),
        }),
        missing_signals: Vec::new(),
        missing_baseline: Vec::new(),
        bypass_unresolved: false,
        reason: (status != "ok").then(|| "declared gap".into()),
        provenance: Map::new(),
    }
}

fn observation(unit_id: &str, at: &str, result: UnitResult) -> TrajectoryObservation {
    TrajectoryObservation {
        unit_id: unit_id.into(),
        at: at.into(),
        result_ref: Some(format!("work/{unit_id}/{at}.json")),
        result,
    }
}

fn request(observations: Vec<TrajectoryObservation>) -> UnitTrajectoryRequest {
    UnitTrajectoryRequest {
        schema: SCHEMA_UNIT_TRAJECTORY_REQUEST.into(),
        observations,
    }
}

#[test]
fn trajectory_keeps_units_and_gaps_separate() {
    let trajectory = unit_trajectory(&request(vec![
        observation("u1", "ckpt-2", result("u1", 2.0, "ok")),
        observation("u1", "ckpt-1", result("u1", 1.0, "ok")),
        observation("u2", "ckpt-1", result("u2", 0.0, "partial")),
    ]));
    assert_eq!(trajectory.status, "partial");
    assert_eq!(trajectory.series.len(), 2);
    let u1 = trajectory
        .series
        .iter()
        .find(|series| series.unit_id == "u1")
        .unwrap();
    assert_eq!(u1.status, "ok");
    assert_eq!(u1.points.iter().map(|p| p.at.as_str()).collect::<Vec<_>>(), vec!["ckpt-1", "ckpt-2"]);
    assert_eq!(u1.points[0].value, Some(1.0));
    let u2 = trajectory
        .series
        .iter()
        .find(|series| series.unit_id == "u2")
        .unwrap();
    assert_eq!(u2.status, "partial");
    assert!(u2.points[0].value.is_none());
    assert_eq!(u2.gaps.len(), 1);
    assert!(!trajectory.gaps.is_empty());
}

#[test]
fn trajectory_rejects_duplicate_points_and_id_mismatch() {
    let duplicate = unit_trajectory(&request(vec![
        observation("u1", "ckpt-1", result("u1", 1.0, "ok")),
        observation("u1", "ckpt-1", result("u1", 2.0, "ok")),
    ]));
    assert_eq!(duplicate.status, "error");
    assert!(duplicate.reason.unwrap().contains("重复"));

    let mismatch = unit_trajectory(&request(vec![observation(
        "u1",
        "ckpt-1",
        result("u2", 1.0, "ok"),
    )]));
    assert_eq!(mismatch.status, "error");
    assert!(mismatch.reason.unwrap().contains("unit_id"));
}

#[test]
fn trajectory_without_observations_is_undetermined() {
    let trajectory = unit_trajectory(&request(Vec::new()));
    assert_eq!(trajectory.status, "undetermined");
    assert!(trajectory.series.is_empty());
    assert!(trajectory.reason.unwrap().contains("observations"));
}
