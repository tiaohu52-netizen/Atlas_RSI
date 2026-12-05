//! Atlas-derived benchmark throughput and phase measurements.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, MeasuredInput, MetricReading, TrainReceipt, TrainState,
    SCHEMA_TRAIN_BENCHMARK, SCHEMA_TRAIN_BENCHMARK_REQUEST};

/// Request for one fixed-workload engine benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRequest {
    /// Measured training context length.
    pub train_ctx: MeasuredInput<u64>,
    /// Measured number of windows.
    pub windows: MeasuredInput<u64>,
    /// Measured number of active target rows.
    pub active_tokens: MeasuredInput<u64>,
    /// Measured backward seconds.
    pub backward_s: MeasuredInput<f64>,
    /// Measured wall seconds.
    pub wall_s: MeasuredInput<f64>,
    /// Measured KL scoring seconds.
    pub kl_s: MeasuredInput<f64>,
    /// Measured optimizer update seconds.
    pub update_s: MeasuredInput<f64>,
    /// Measured global gradient norm.
    pub grad_norm: MeasuredInput<f64>,
    /// Measured weighted loss sum.
    pub loss: MeasuredInput<f64>,
}

/// Derived benchmark readings with independent states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Processed token positions.
    pub positions: MetricReading,
    /// Backward positions per second.
    pub throughput_positions_per_second: MetricReading,
    /// Backward seconds per window.
    pub seconds_per_window: MetricReading,
    /// Active target rows divided by processed positions.
    pub active_fraction: MetricReading,
    /// Backward seconds divided by wall seconds.
    pub backward_share: MetricReading,
    /// KL seconds divided by wall seconds.
    pub kl_share: MetricReading,
    /// Update seconds divided by wall seconds.
    pub update_share: MetricReading,
    /// Measured gradient norm.
    pub grad_norm: MetricReading,
    /// Measured loss sum.
    pub loss: MetricReading,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for BenchmarkResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute benchmark readings without imputing absent measurements.
pub fn evaluate_benchmark(request: &BenchmarkRequest) -> BenchmarkResult {
    let input_sources = [
        request.train_ctx.source.clone(), request.windows.source.clone(),
        request.active_tokens.source.clone(), request.backward_s.source.clone(),
        request.wall_s.source.clone(), request.kl_s.source.clone(),
        request.update_s.source.clone(), request.grad_norm.source.clone(),
        request.loss.source.clone(),
    ].into_iter().flatten().collect();
    let mut result = BenchmarkResult {
        schema: SCHEMA_TRAIN_BENCHMARK.into(),
        status: TrainState::Ready,
        positions: reading("train_positions", "count"),
        throughput_positions_per_second: reading("train_throughput", "count/seconds"),
        seconds_per_window: reading("train_seconds_per_window", "seconds/count"),
        active_fraction: reading("train_share", "ratio"),
        backward_share: reading("train_share", "ratio"),
        kl_share: reading("train_share", "ratio"),
        update_share: reading("train_share", "ratio"),
        grad_norm: reading("measurement", "scalar"),
        loss: reading("measurement", "nll"),
        reason: None,
        receipt: TrainReceipt::new(
            "train.benchmark",
            SCHEMA_TRAIN_BENCHMARK_REQUEST,
            SCHEMA_TRAIN_BENCHMARK,
            request,
            vec![
                "train_positions".into(), "train_throughput".into(),
                "train_seconds_per_window".into(), "train_share".into(),
            ],
            Vec::new(),
            json!({
                "train_ctx": request.train_ctx.value,
                "windows": request.windows.value,
                "active_tokens": request.active_tokens.value,
                "backward_s": request.backward_s.value,
                "wall_s": request.wall_s.value,
                "kl_s": request.kl_s.value,
                "update_s": request.update_s.value,
                "grad_norm": request.grad_norm.value,
                "loss": request.loss.value,
            }),
            input_sources,
        ),
    };
    evaluate_binary(&mut result.positions, "train_positions", &number(&request.train_ctx), &number(&request.windows), true);
    evaluate_binary(&mut result.seconds_per_window, "train_seconds_per_window", &request.backward_s, &number(&request.windows), false);
    if result.positions.status == TrainState::Ready {
        let positions = MeasuredInput::supplied(result.positions.value.unwrap());
        evaluate_binary(&mut result.throughput_positions_per_second, "train_throughput", &positions, &request.backward_s, false);
        evaluate_binary(&mut result.active_fraction, "train_share", &number(&request.active_tokens), &positions, false);
    } else {
        copy_gap(&mut result.throughput_positions_per_second, &result.positions);
        copy_gap(&mut result.active_fraction, &result.positions);
    }
    evaluate_binary(&mut result.backward_share, "train_share", &request.backward_s, &request.wall_s, false);
    evaluate_binary(&mut result.kl_share, "train_share", &request.kl_s, &request.wall_s, false);
    evaluate_binary(&mut result.update_share, "train_share", &request.update_s, &request.wall_s, false);
    measured(&request.grad_norm, &mut result.grad_norm);
    measured(&request.loss, &mut result.loss);
    let readings = [
        &result.positions, &result.throughput_positions_per_second, &result.seconds_per_window,
        &result.active_fraction, &result.backward_share, &result.kl_share, &result.update_share,
        &result.grad_norm, &result.loss,
    ];
    result.status = aggregate_status(readings.iter().map(|reading| reading.status));
    let reasons = readings.iter().filter_map(|reading| reading.reason.clone()).collect::<Vec<_>>();
    result.reason = (!reasons.is_empty()).then(|| reasons.join("; "));
    seal(&mut result);
    result
}

fn reading(formula: &str, unit: &str) -> MetricReading {
    MetricReading { status: TrainState::Ready, value: None, unit: unit.into(), formula: formula.into(), reason: None }
}

fn number(input: &MeasuredInput<u64>) -> MeasuredInput<f64> {
    MeasuredInput { value: input.value.map(|value| value as f64), source: input.source.clone(), backend: input.backend.clone() }
}

fn measured(input: &MeasuredInput<f64>, output: &mut MetricReading) {
    output.status = input.state();
    output.value = input.value.filter(|value| value.is_finite());
    if input.value.is_some() && !input.value.unwrap().is_finite() {
        output.status = TrainState::Undetermined;
        output.reason = Some("measurement must be finite".into());
    } else {
        output.reason = input.reason();
    }
}

fn evaluate_binary(
    output: &mut MetricReading,
    formula: &str,
    left: &MeasuredInput<f64>,
    right: &MeasuredInput<f64>,
    allow_zero_denominator: bool,
) {
    let status = aggregate_status([left.state(), right.state()]);
    let reason = [left.reason(), right.reason()].into_iter().flatten().collect::<Vec<_>>().join("; ");
    let (Some(left), Some(right)) = (left.value, right.value) else {
        set_gap(output, status, reason);
        return;
    };
    if !left.is_finite() || !right.is_finite() {
        set_gap(output, TrainState::Undetermined, "benchmark inputs must be finite".into());
        return;
    }
    if left < 0.0 || right < 0.0 || (!allow_zero_denominator && right == 0.0) {
        set_gap(output, TrainState::Undetermined, "benchmark inputs must be nonnegative with a positive denominator".into());
        return;
    }
    match atlas_compute::eval_finite_scalar(formula, &[atlas_formula::Value::Scalar(left), atlas_formula::Value::Scalar(right)]) {
        Ok(value) => output.value = Some(value),
        Err(error) => set_gap(output, TrainState::Undetermined, error.to_string()),
    }
}

fn copy_gap(output: &mut MetricReading, input: &MetricReading) {
    output.status = input.status;
    output.value = None;
    output.reason = input.reason.clone();
}

fn set_gap(output: &mut MetricReading, status: TrainState, reason: String) {
    output.status = status;
    output.value = None;
    output.reason = (!reason.is_empty()).then_some(reason);
}
