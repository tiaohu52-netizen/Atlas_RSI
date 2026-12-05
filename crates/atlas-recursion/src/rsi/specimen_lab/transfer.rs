//! Compare a frozen prediction file with a separately produced capture. The digest binds
//! the submitted predictions. Its creation time is established by the experimenter.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{digest, LabRequest};

/// Versioned schema identifier carried by prediction and observation attachments.
pub const SCHEMA_TRANSFER: &str = "atlas.specimen_transfer/1";

/// Tuple that identifies one comparable number: case, target, model content and observation condition.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct Coordinate {
    /// Case identifier inside the owning lab request; scopes the coordinate within one request.
    pub case_id: String,
    /// Dotted label of the measured quantity, such as retrieval dot role dot arm.
    pub target: String,
    /// sha256 digest of the model content; prediction and observation sides must carry the same value.
    pub model_digest: String,
    /// Digest of the observation condition; must be a sha256 digest.
    pub conditions_digest: String,
}

/// Pre-observation forecast at one coordinate, with the absolute tolerance that decides it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Prediction {
    /// Coordinate this forecast applies to; flattened into the parent object.
    #[serde(flatten)]
    pub coordinate: Coordinate,
    /// Theory that produced the forecast; must be non-empty.
    pub theory: String,
    /// Forecasted binary64 value; must be finite.
    pub value: f64,
    /// Absolute tolerance; non-negative, and an error at most this value counts as within tolerance.
    pub tolerance: f64,
}

/// One externally produced reading at a coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Measurement {
    /// Coordinate the reading belongs to; flattened into the parent object.
    #[serde(flatten)]
    pub coordinate: Coordinate,
    /// Observed binary64 value; must be finite.
    pub value: f64,
}

/// Prediction and observation artifacts bound to one model, source and condition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Transfer {
    /// Identifier that must equal `SCHEMA_TRANSFER`.
    pub schema: String,
    /// Producer of the artifacts; must be non-empty.
    pub source: String,
    /// Observation condition label; non-empty and shared by both sides.
    pub condition: String,
    /// Model content digest that every coordinate repeats.
    pub model_digest: String,
    /// Frozen forecasts, each carrying its own tolerance.
    pub predictions: Vec<Prediction>,
    /// Readings, at most one per coordinate.
    pub observations: Vec<Measurement>,
}

/// Outcome of comparing one forecast with its reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransferStatus {
    /// A reading exists and its absolute error is at most the declared tolerance.
    WithinTolerance,
    /// A reading exists and its absolute error exceeds the declared tolerance.
    Refuted,
    /// No reading was supplied for this coordinate.
    AwaitingObservation,
}

/// One forecast paired with its optional reading and the resulting status.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    /// Forecast side of the pair, copied from the input.
    pub prediction: Prediction,
    /// Reading at the same coordinate; absent when none was supplied.
    pub observed: Option<f64>,
    /// Absolute difference of reading and forecast; absent together with `observed`.
    pub absolute_error: Option<f64>,
    /// Classification derived from `absolute_error` and the declared tolerance.
    pub status: TransferStatus,
}

/// Comparison result over one bound model and condition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransferReport {
    /// Digest over model digest, condition, source and the prediction list.
    pub prediction_digest: String,
    /// Digest over the same binding fields and the observation list.
    pub observation_digest: String,
    /// One entry per prediction, in input order.
    pub comparisons: Vec<Comparison>,
    /// Coordinates carrying a reading but no forecast.
    pub observations_without_predictions: Vec<Coordinate>,
}

fn is_digest(text: &str) -> bool {
    text.strip_prefix("sha256:")
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

impl Transfer {
    fn validate_coordinate(&self, coordinate: &Coordinate) -> Result<(), String> {
        if coordinate.model_digest != self.model_digest
            || !is_digest(&coordinate.conditions_digest)
            || coordinate.case_id.trim().is_empty()
            || coordinate.target.trim().is_empty()
        {
            return Err(format!(
                "未绑定同一模型、观察条件和目标：{} / {}",
                coordinate.case_id, coordinate.target
            ));
        }
        Ok(())
    }
}

fn read_anchor(json: &Value) -> Result<Transfer, String> {
    serde_json::from_value(json.get("anchor").unwrap_or(json).clone())
        .map_err(|e| format!("外部证据 anchor: {e}"))
}

/// Take a separate pre-observation prediction artifact without replacing any prior claim.
pub fn attach_predictions(request: &mut LabRequest, json: &Value) -> Result<(), String> {
    if request.transfer.is_some() {
        return Err("--predictions 不覆盖请求中已声明的 transfer；请选择一种预测来源".into());
    }
    let predeclared = read_anchor(json)?;
    if predeclared.predictions.is_empty() || !predeclared.observations.is_empty() {
        return Err("预报附件须含至少一个冻结预报且不能带观测".into());
    }
    request.transfer = Some(predeclared);
    Ok(())
}

/// Attach only observations. Predictions from an already revealed worker report cannot
/// enter through this route. The public component also accepts a fully assembled request.
pub fn attach_observations(request: &mut LabRequest, json: &Value) -> Result<(), String> {
    let anchor = read_anchor(json)?;
    let predeclared = request
        .transfer
        .as_mut()
        .ok_or("--observations 需要请求预先声明 transfer 模型和条件")?;
    if anchor.schema != SCHEMA_TRANSFER
        || predeclared.schema != anchor.schema
        || predeclared.model_digest != anchor.model_digest
        || predeclared.condition != anchor.condition
        || predeclared.source != anchor.source
    {
        return Err("预报与观测须绑定同一模型、来源及条件".into());
    }
    if !predeclared.observations.is_empty() || !anchor.predictions.is_empty() {
        return Err("观测附件应只提供观测，预报文件应只提供预报".into());
    }
    predeclared.observations = anchor.observations;
    Ok(())
}

/// Validate schema, digests and coordinates, pair readings with forecasts by coordinate and classify each pair by absolute error.
pub fn compare(input: &Transfer) -> Result<TransferReport, String> {
    if input.schema != SCHEMA_TRANSFER
        || !is_digest(&input.model_digest)
        || input.condition.trim().is_empty()
        || input.source.trim().is_empty()
    {
        return Err("外部测量需要模型内容摘要、条件和来源".into());
    }
    let mut seen = BTreeSet::new();
    let mut observations = BTreeMap::new();
    for measurement in &input.observations {
        input.validate_coordinate(&measurement.coordinate)?;
        if !measurement.value.is_finite()
            || observations
                .insert(measurement.coordinate.clone(), measurement.value)
                .is_some()
        {
            return Err("每个外部观测坐标应提供唯一有限读数".into());
        }
    }
    let mut comparisons = Vec::new();
    for prediction in &input.predictions {
        input.validate_coordinate(&prediction.coordinate)?;
        if !seen.insert(prediction.coordinate.clone())
            || prediction.theory.trim().is_empty()
            || !prediction.value.is_finite()
            || !prediction.tolerance.is_finite()
            || prediction.tolerance < 0.0
        {
            return Err("每题须预交一个理论、有限预报和绝对容差".into());
        }
        let observed = observations.remove(&prediction.coordinate);
        let absolute_error = observed.map(|v| (v - prediction.value).abs());
        let status = match absolute_error {
            Some(error) if !error.is_finite() => return Err("模型读数的绝对差超出浮点范围".into()),
            Some(error) if error <= prediction.tolerance => TransferStatus::WithinTolerance,
            Some(_) => TransferStatus::Refuted,
            None => TransferStatus::AwaitingObservation,
        };
        comparisons.push(Comparison {
            prediction: prediction.clone(),
            observed,
            absolute_error,
            status,
        });
    }
    Ok(TransferReport {
        prediction_digest: digest(&(
            &input.model_digest,
            &input.condition,
            &input.source,
            &input.predictions,
        ))?,
        observation_digest: digest(&(
            &input.model_digest,
            &input.condition,
            &input.source,
            &input.observations,
        ))?,
        comparisons,
        observations_without_predictions: observations.into_keys().collect(),
    })
}

#[cfg(test)]
mod tests;
