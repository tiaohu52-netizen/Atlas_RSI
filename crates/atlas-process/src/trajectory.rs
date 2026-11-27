//! Macro trajectory: per-unit response series with explicit gaps.
//!
//! A trajectory is not a total score. Each unit keeps its own points, statuses
//! and missing observations; Atlas never averages unlike units into one number.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::UnitResult;

/// Trajectory request contract.
pub const SCHEMA_UNIT_TRAJECTORY_REQUEST: &str = "atlas.unit_trajectory_request/1";
/// Trajectory result contract.
pub const SCHEMA_UNIT_TRAJECTORY: &str = "atlas.unit_trajectory/1";

/// One unit observation at a checkpoint/time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrajectoryObservation {
    /// Unit id.
    pub unit_id: String,
    /// Stable checkpoint/time label (opaque).
    pub at: String,
    /// Optional evidence artifact reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<String>,
    /// Unit result at this point.
    pub result: UnitResult,
}

/// Trajectory request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitTrajectoryRequest {
    /// Schema id.
    pub schema: String,
    /// Observations, explicitly ordered by their producer.
    #[serde(default)]
    pub observations: Vec<TrajectoryObservation>,
}

/// One point in a unit series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitPoint {
    /// Checkpoint/time label.
    pub at: String,
    /// Status of the underlying unit result.
    pub status: String,
    /// Response value, only when the source result is `ok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Why the point is not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Optional evidence artifact reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<String>,
}

/// One unit series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitSeries {
    /// Unit id.
    pub unit_id: String,
    /// `ok` / `partial` / `undetermined` / `error`.
    pub status: String,
    /// Points in ascending `at` order.
    #[serde(default)]
    pub points: Vec<UnitPoint>,
    /// Points that did not produce an ok response.
    #[serde(default)]
    pub gaps: Vec<String>,
}

/// Trajectory result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitTrajectoryResult {
    /// Schema id.
    pub schema: String,
    /// `ok` / `partial` / `undetermined` / `error`.
    pub status: String,
    /// Per-unit series; there is deliberately no total score.
    #[serde(default)]
    pub series: Vec<UnitSeries>,
    /// Cross-series gaps.
    #[serde(default)]
    pub gaps: Vec<String>,
    /// Why the trajectory is not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

fn result_value(result: &UnitResult) -> Option<f64> {
    result.response.as_ref().map(|response| response.value)
}

/// Build a per-unit trajectory. Missing/error points stay in their own series;
/// no unit is dropped and no total score is computed.
pub fn unit_trajectory(request: &UnitTrajectoryRequest) -> UnitTrajectoryResult {
    let mut provenance = Map::new();
    provenance.insert(
        "n_observations".into(),
        Value::Number(serde_json::Number::from(request.observations.len())),
    );
    let mut result = UnitTrajectoryResult {
        schema: SCHEMA_UNIT_TRAJECTORY.into(),
        status: "undetermined".into(),
        series: Vec::new(),
        gaps: Vec::new(),
        reason: None,
        provenance,
    };
    if request.schema != SCHEMA_UNIT_TRAJECTORY_REQUEST {
        result.status = "error".into();
        result.reason = Some(format!(
            "schema 必须是 {SCHEMA_UNIT_TRAJECTORY_REQUEST}，实际是 {}",
            request.schema
        ));
        return result;
    }
    if request.observations.is_empty() {
        result.status = "undetermined".into();
        result.reason = Some("没有 observations；不生成空轨迹".into());
        return result;
    }
    let mut by_unit: BTreeMap<String, Vec<&TrajectoryObservation>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for observation in &request.observations {
        if observation.unit_id.trim().is_empty() || observation.at.trim().is_empty() {
            result.status = "error".into();
            result.reason = Some("observation 的 unit_id/at 不能为空".into());
            return result;
        }
        if !seen.insert((observation.unit_id.as_str(), observation.at.as_str())) {
            result.status = "error".into();
            result.reason = Some(format!(
                "重复的轨迹点：`{}` @ `{}`",
                observation.unit_id, observation.at
            ));
            return result;
        }
        if observation.result.unit_id != observation.unit_id {
            result.status = "error".into();
            result.reason = Some(format!(
                "observation `{}` 的 result.unit_id=`{}` 不一致",
                observation.at, observation.result.unit_id
            ));
            return result;
        }
        by_unit
            .entry(observation.unit_id.clone())
            .or_default()
            .push(observation);
    }

    let mut series = Vec::new();
    let mut any_partial = false;
    let mut any_error = false;
    for (unit_id, mut observations) in by_unit {
        observations.sort_by(|left, right| left.at.cmp(&right.at));
        let mut points = Vec::new();
        let mut gaps = Vec::new();
        let mut has_ok = false;
        let mut has_gap = false;
        for observation in observations {
            let status = observation.result.status.clone();
            let value = if status == "ok" {
                has_ok = true;
                let value = result_value(&observation.result);
                if value.is_none() {
                    gaps.push(format!(
                        "`{}` @ `{}` status=ok 但缺 response",
                        unit_id, observation.at
                    ));
                    has_gap = true;
                }
                value
            } else {
                has_gap = true;
                gaps.push(format!(
                    "`{}` @ `{}` status={}{}",
                    unit_id,
                    observation.at,
                    status,
                    observation
                        .result
                        .reason
                        .as_ref()
                        .map(|reason| format!("：{reason}"))
                        .unwrap_or_default()
                ));
                None
            };
            points.push(UnitPoint {
                at: observation.at.clone(),
                status,
                value,
                reason: observation.result.reason.clone(),
                result_ref: observation.result_ref.clone(),
            });
        }
        let status = if points.iter().any(|point| point.status == "error") {
            any_error = true;
            "error"
        } else if has_gap {
            any_partial = true;
            "partial"
        } else {
            "ok"
        };
        if !has_ok && has_gap {
            any_partial = true;
        }
        series.push(UnitSeries {
            unit_id,
            status: status.into(),
            points,
            gaps,
        });
    }
    result.status = if any_error {
        "error".into()
    } else if any_partial {
        "partial".into()
    } else {
        "ok".into()
    };
    result.gaps = series
        .iter()
        .flat_map(|item| item.gaps.iter().cloned())
        .collect();
    result.series = series;
    result
}
