//! Derived NLL, throughput, timing, and gradient measurements.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, MeasuredInput, MetricReading, TrainReceipt,
    TrainState, SCHEMA_TRAIN_MEASUREMENTS, SCHEMA_TRAIN_MEASUREMENTS_REQUEST};

/// Request for derived training measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasurementsRequest {
    /// Baseline mean NLL.
    pub baseline_nll: MeasuredInput<f64>,
    /// Comparison-arm mean NLL.
    pub arm_nll: MeasuredInput<f64>,
    /// Number of processed positions.
    pub positions: MeasuredInput<u64>,
    /// Elapsed seconds.
    pub seconds: MeasuredInput<f64>,
    /// Number of processing windows.
    pub windows: MeasuredInput<u64>,
    /// Baseline gradient slice in a shared coordinate order.
    pub baseline_gradient: MeasuredInput<Vec<f64>>,
    /// Comparison-arm gradient slice in the same coordinate order.
    pub arm_gradient: MeasuredInput<Vec<f64>>,
}

/// Derived metrics with independent states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasurementsResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Arm minus baseline NLL.
    pub nll_delta: MetricReading,
    /// `(arm - baseline) / baseline`.
    pub nll_relative_delta: MetricReading,
    /// Positions per second.
    pub throughput_positions_per_second: MetricReading,
    /// Seconds per window.
    pub seconds_per_window: MetricReading,
    /// Gradient cosine similarity.
    pub gradient_cosine: MetricReading,
    /// Baseline gradient norm divided by arm gradient norm.
    pub gradient_norm_ratio: MetricReading,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for MeasurementsResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute all derived measurements while preserving each missing state.
pub fn evaluate_measurements(request: &MeasurementsRequest) -> MeasurementsResult {
    let input_sources = [
        request.baseline_nll.source.clone(), request.arm_nll.source.clone(),
        request.positions.source.clone(), request.seconds.source.clone(),
        request.windows.source.clone(), request.baseline_gradient.source.clone(),
        request.arm_gradient.source.clone(),
    ].into_iter().flatten().collect();
    let mut result = MeasurementsResult {
        schema: SCHEMA_TRAIN_MEASUREMENTS.into(),
        status: TrainState::Ready,
        nll_delta: MetricReading {
            status: TrainState::Ready, value: None, unit: "nll".into(),
            formula: "train_nll_delta".into(), reason: None,
        },
        nll_relative_delta: MetricReading {
            status: TrainState::Ready, value: None, unit: "ratio".into(),
            formula: "train_nll_relative_delta".into(), reason: None,
        },
        throughput_positions_per_second: MetricReading {
            status: TrainState::Ready, value: None, unit: "count/seconds".into(),
            formula: "train_throughput".into(), reason: None,
        },
        seconds_per_window: MetricReading {
            status: TrainState::Ready, value: None, unit: "seconds/count".into(),
            formula: "train_seconds_per_window".into(), reason: None,
        },
        gradient_cosine: MetricReading {
            status: TrainState::Ready, value: None, unit: "cosine".into(),
            formula: "slice_cos".into(), reason: None,
        },
        gradient_norm_ratio: MetricReading {
            status: TrainState::Ready, value: None, unit: "ratio".into(),
            formula: "slice_norm_ratio".into(), reason: None,
        },
        reason: None,
        receipt: TrainReceipt::new(
            "train.measurements",
            SCHEMA_TRAIN_MEASUREMENTS_REQUEST,
            SCHEMA_TRAIN_MEASUREMENTS,
            request,
            vec![
                "train_nll_delta".into(),
                "train_nll_relative_delta".into(),
                "train_throughput".into(),
                "train_seconds_per_window".into(),
                "slice_cos".into(),
                "slice_norm_ratio".into(),
            ],
            Vec::new(),
            json!({
                "baseline_nll": request.baseline_nll.value,
                "arm_nll": request.arm_nll.value,
                "positions": request.positions.value,
                "seconds": request.seconds.value,
                "windows": request.windows.value,
                "baseline_gradient_len": request.baseline_gradient.value.as_ref().map(Vec::len),
                "arm_gradient_len": request.arm_gradient.value.as_ref().map(Vec::len),
            }),
            input_sources,
        ),
    };
    compute_nll(&request.baseline_nll, &request.arm_nll, &mut result.nll_delta, &mut result.nll_relative_delta);
    compute_rate(
        &request.positions, &request.seconds,
        "train_throughput", "count/seconds", &mut result.throughput_positions_per_second,
    );
    compute_rate(
        &request.seconds, &request.windows,
        "train_seconds_per_window", "seconds/count", &mut result.seconds_per_window,
    );
    compute_gradients(&request.baseline_gradient, &request.arm_gradient, &mut result.gradient_cosine, &mut result.gradient_norm_ratio);
    let readings = [
        &result.nll_delta, &result.nll_relative_delta, &result.throughput_positions_per_second,
        &result.seconds_per_window, &result.gradient_cosine, &result.gradient_norm_ratio,
    ];
    result.status = aggregate_status(readings.iter().map(|reading| reading.status));
    let reasons = readings.iter().filter_map(|reading| reading.reason.clone()).collect::<Vec<_>>();
    result.reason = (!reasons.is_empty()).then(|| reasons.join("; "));
    seal(&mut result);
    result
}

fn compute_nll(
    baseline: &MeasuredInput<f64>,
    arm: &MeasuredInput<f64>,
    delta: &mut MetricReading,
    relative: &mut MetricReading,
) {
    let status = aggregate_status([baseline.state(), arm.state()]);
    let reason = [baseline.reason(), arm.reason()].into_iter().flatten().collect::<Vec<_>>().join("; ");
    let (Some(base), Some(other)) = (baseline.value, arm.value) else {
        set_gap(delta, status, reason.clone());
        set_gap(relative, status, reason);
        return;
    };
    if !base.is_finite() || !other.is_finite() {
        let reason = "NLL measurements must be finite".to_string();
        set_gap(delta, TrainState::Undetermined, reason.clone());
        set_gap(relative, TrainState::Undetermined, reason);
        return;
    }
    match atlas_compute::eval_finite_scalar(
        delta.formula.as_str(),
        &[atlas_formula::Value::Scalar(base), atlas_formula::Value::Scalar(other)],
    ) {
        Ok(value) => delta.value = Some(value),
        Err(error) => set_gap(delta, TrainState::Undetermined, error.to_string()),
    }
    match atlas_compute::eval_finite_scalar(
        relative.formula.as_str(),
        &[atlas_formula::Value::Scalar(base), atlas_formula::Value::Scalar(other)],
    ) {
        Ok(value) => relative.value = Some(value),
        Err(error) => set_gap(relative, TrainState::Undetermined, error.to_string()),
    }
}

trait Numeric: Copy {
    fn as_f64(self) -> f64;
}

impl Numeric for u64 {
    fn as_f64(self) -> f64 {
        self as f64
    }
}

impl Numeric for f64 {
    fn as_f64(self) -> f64 {
        self
    }
}

fn compute_rate(
    numerator: &MeasuredInput<impl Numeric>,
    denominator: &MeasuredInput<impl Numeric>,
    formula: &str,
    unit: &str,
    reading: &mut MetricReading,
) {
    let status = aggregate_status([numerator.state(), denominator.state()]);
    let reason = [numerator.reason(), denominator.reason()].into_iter().flatten().collect::<Vec<_>>().join("; ");
    let (Some(numerator), Some(denominator)) = (numerator.value, denominator.value) else {
        set_gap(reading, status, reason);
        return;
    };
    let numerator = numerator.as_f64();
    let denominator = denominator.as_f64();
    if !numerator.is_finite() || !denominator.is_finite() {
        set_gap(reading, TrainState::Undetermined, "rate inputs must be finite".into());
        return;
    }
    if numerator < 0.0 || denominator <= 0.0 {
        set_gap(reading, TrainState::Undetermined, "rate numerator must be nonnegative and denominator positive".into());
        return;
    }
    match atlas_compute::eval_finite_scalar(
        formula,
        &[atlas_formula::Value::Scalar(numerator), atlas_formula::Value::Scalar(denominator)],
    ) {
        Ok(value) => {
            reading.value = Some(value);
            reading.unit = unit.into();
        }
        Err(error) => set_gap(reading, TrainState::Undetermined, error.to_string()),
    }
}

fn compute_gradients(
    baseline: &MeasuredInput<Vec<f64>>,
    arm: &MeasuredInput<Vec<f64>>,
    cosine: &mut MetricReading,
    norm_ratio: &mut MetricReading,
) {
    let status = aggregate_status([baseline.state(), arm.state()]);
    let reason = [baseline.reason(), arm.reason()].into_iter().flatten().collect::<Vec<_>>().join("; ");
    let (Some(base), Some(other)) = (baseline.value.as_ref(), arm.value.as_ref()) else {
        set_gap(cosine, status, reason.clone());
        set_gap(norm_ratio, status, reason);
        return;
    };
    if base.is_empty() || other.is_empty() {
        let reason = "gradient slices must be nonempty".to_string();
        set_gap(cosine, TrainState::Undetermined, reason.clone());
        set_gap(norm_ratio, TrainState::Undetermined, reason);
        return;
    }
    if base.iter().chain(other).any(|value| !value.is_finite()) {
        let reason = "gradient slices must contain only finite values".to_string();
        set_gap(cosine, TrainState::Undetermined, reason.clone());
        set_gap(norm_ratio, TrainState::Undetermined, reason);
        return;
    }
    let args = [atlas_formula::Value::Vector(base.clone()), atlas_formula::Value::Vector(other.clone())];
    match atlas_compute::eval_finite_scalar(cosine.formula.as_str(), &args) {
        Ok(value) => cosine.value = Some(value),
        Err(error) => set_gap(cosine, TrainState::Undetermined, error.to_string()),
    }
    match atlas_compute::eval_finite_scalar(norm_ratio.formula.as_str(), &args) {
        Ok(value) => norm_ratio.value = Some(value),
        Err(error) => set_gap(norm_ratio, TrainState::Undetermined, error.to_string()),
    }
}

fn set_gap(reading: &mut MetricReading, status: TrainState, reason: String) {
    reading.status = status;
    reading.value = None;
    reading.reason = (!reason.is_empty()).then_some(reason);
}
