//! Shared typed training-measurement contracts.

use serde::{Deserialize, Serialize};

/// State of a computed quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrainState {
    /// The quantity was computed from supplied measurements.
    Ready,
    /// A required measurement was not supplied.
    Missing,
    /// The supplied measurements do not determine the quantity.
    Undetermined,
    /// A named external backend must supply a measurement.
    NeedsBackend,
}

impl TrainState {
    /// Stable string form.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Missing => "missing",
            Self::Undetermined => "undetermined",
            Self::NeedsBackend => "needs_backend",
        }
    }
}

/// Source identity for one supplied measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvidenceRef {
    /// Caller-visible source name or URI.
    pub source: String,
    /// Optional content digest supplied by the producer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// A measured value, an explicit gap, or a named backend requirement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasuredInput<T> {
    /// Supplied measurement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<T>,
    /// Measurement provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<EvidenceRef>,
    /// Backend expected to supply the value when it is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

impl<T> MeasuredInput<T> {
    /// Construct a supplied measurement without provenance.
    pub fn supplied(value: T) -> Self {
        Self { value: Some(value), source: None, backend: None }
    }

    /// Construct an explicit missing measurement.
    pub fn missing() -> Self {
        Self { value: None, source: None, backend: None }
    }

    /// State implied by the input container.
    pub fn state(&self) -> TrainState {
        if self.value.is_some() {
            TrainState::Ready
        } else if self.backend.is_some() {
            TrainState::NeedsBackend
        } else {
            TrainState::Missing
        }
    }

    /// Reason for an absent value.
    pub fn reason(&self) -> Option<String> {
        match (&self.value, &self.backend) {
            (None, Some(backend)) => Some(format!("measurement requires backend `{backend}`")),
            (None, None) => Some("measurement was not supplied".into()),
            _ => None,
        }
    }
}

/// One paired observation used by chapter and inference operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedObservation {
    /// Stable pair identity.
    pub id: String,
    /// Baseline measurement.
    pub baseline: MeasuredInput<f64>,
    /// Comparison-arm measurement.
    pub arm: MeasuredInput<f64>,
}

/// A named gap retained while other pairs are aggregated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationGap {
    /// Pair identity.
    pub id: String,
    /// Gap state.
    pub status: TrainState,
    /// Specific reason.
    pub reason: String,
}

/// A deterministic percentile interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceInterval {
    /// Lower endpoint.
    pub lower: f64,
    /// Upper endpoint.
    pub upper: f64,
    /// Caller-declared confidence level.
    pub confidence_level: f64,
    /// Interval algorithm recorded for replay.
    pub method: String,
}

/// One derived scalar metric with its state and formula binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricReading {
    /// Computation state.
    pub status: TrainState,
    /// Computed value when ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Unit label.
    pub unit: String,
    /// Formula or kernel name.
    pub formula: String,
    /// Reason when not ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

pub(crate) fn aggregate_status(states: impl IntoIterator<Item = TrainState>) -> TrainState {
    let mut status = TrainState::Ready;
    for next in states {
        status = match (status, next) {
            (TrainState::NeedsBackend, _) | (_, TrainState::NeedsBackend) => TrainState::NeedsBackend,
            (TrainState::Missing, _) | (_, TrainState::Missing) => TrainState::Missing,
            (TrainState::Undetermined, _) | (_, TrainState::Undetermined) => TrainState::Undetermined,
            _ => TrainState::Ready,
        };
    }
    status
}
