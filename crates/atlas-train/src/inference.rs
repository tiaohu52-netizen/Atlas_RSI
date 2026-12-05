//! Deterministic paired bootstrap intervals and sign-flip permutation tests.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;

use crate::observation::{read_delta, sources};
use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, ConfidenceInterval, ObservationGap, PairedObservation,
    TrainReceipt, TrainState, SCHEMA_TRAIN_PAIRED_INFERENCE,
    SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST};

/// Paired inference statistic identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PairedInferenceEstimator {
    /// Mean of arm-minus-baseline paired differences.
    MeanDifference,
}

/// Request for deterministic paired inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedInferenceRequest {
    /// Ordered paired observations.
    pub observations: Vec<PairedObservation>,
    /// Confidence level for the bootstrap interval.
    pub confidence_level: f64,
    /// Number of bootstrap resamples.
    pub bootstrap_resamples: usize,
    /// Number of Monte Carlo sign-flip permutations.
    pub permutations: usize,
    /// Caller-provided random seed.
    pub seed: u64,
    /// Explicit statistic estimator.
    pub estimator: PairedInferenceEstimator,
}

/// Paired inference result with all gaps retained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedInferenceResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Estimator used for the statistic.
    pub estimator: PairedInferenceEstimator,
    /// Number of complete pairs.
    pub n_observed: usize,
    /// Number of incomplete pairs.
    pub n_missing: usize,
    /// Observed mean paired difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_mean_delta: Option<f64>,
    /// Paired percentile bootstrap interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_ci: Option<ConfidenceInterval>,
    /// Two-sided Monte Carlo sign-flip permutation p-value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permutation_p_value: Option<f64>,
    /// Retained incomplete observations.
    pub gaps: Vec<ObservationGap>,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for PairedInferenceResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute deterministic paired bootstrap and permutation results.
pub fn evaluate_paired_inference(request: &PairedInferenceRequest) -> PairedInferenceResult {
    let permutation_seed = request.seed ^ 0x9e3779b97f4a7c15;
    let input_sources = request.observations.iter().flat_map(sources).collect();
    let mut result = PairedInferenceResult {
        schema: SCHEMA_TRAIN_PAIRED_INFERENCE.into(),
        status: TrainState::Ready,
        estimator: request.estimator,
        n_observed: 0,
        n_missing: 0,
        observed_mean_delta: None,
        bootstrap_ci: None,
        permutation_p_value: None,
        gaps: Vec::new(),
        reason: None,
        receipt: TrainReceipt::new(
            "train.paired_inference",
            SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST,
            SCHEMA_TRAIN_PAIRED_INFERENCE,
            request,
            vec!["train_mean".into()],
            vec![
                "splitmix64".into(),
                "paired_percentile_bootstrap_linear".into(),
                "two_sided_sign_flip_permutation_plus_one".into(),
            ],
            json!({
                "estimator": request.estimator,
                "confidence_level": request.confidence_level,
                "bootstrap_resamples": request.bootstrap_resamples,
                "permutations": request.permutations,
                "seed": request.seed,
                "bootstrap_seed": request.seed,
                "permutation_seed": permutation_seed,
                "permutation_seed_domain": "seed xor 0x9e3779b97f4a7c15",
            }),
            input_sources,
        ),
    };
    let mut ids = BTreeSet::new();
    for observation in &request.observations {
        if !ids.insert(observation.id.as_str()) {
            result.status = TrainState::Undetermined;
            result.reason = Some(format!("duplicate observation id `{}`", observation.id));
            seal(&mut result);
            return result;
        }
    }
    if !request.confidence_level.is_finite() || !(0.0..1.0).contains(&request.confidence_level) {
        result.status = TrainState::Undetermined;
        result.reason = Some("confidence_level must be in (0,1)".into());
        seal(&mut result);
        return result;
    }
    if request.bootstrap_resamples == 0 || request.permutations == 0 {
        result.status = TrainState::Undetermined;
        result.reason = Some("bootstrap_resamples and permutations must be positive".into());
        seal(&mut result);
        return result;
    }
    if request.observations.is_empty() {
        result.status = TrainState::Missing;
        result.reason = Some("no paired observations were supplied".into());
        seal(&mut result);
        return result;
    }
    let mut deltas = Vec::new();
    let mut states = Vec::new();
    for observation in &request.observations {
        let reading = read_delta(observation);
        if let Some(delta) = reading.delta {
            deltas.push(delta);
        } else {
            result.gaps.push(ObservationGap {
                id: observation.id.clone(),
                status: reading.status,
                reason: reading.reason.unwrap_or_else(|| "paired difference is unavailable".into()),
            });
        }
        states.push(reading.status);
    }
    result.n_observed = deltas.len();
    result.n_missing = result.gaps.len();
    if deltas.is_empty() {
        result.status = aggregate_status(states);
        result.reason = Some("no complete paired observation was observed".into());
        seal(&mut result);
        return result;
    }
    let observed = match atlas_compute::eval_finite_scalar(
        "train_mean",
        &[atlas_formula::Value::Vector(deltas.clone())],
    ) {
        Ok(value) => value,
        Err(error) => {
            result.status = TrainState::Undetermined;
            result.reason = Some(error.to_string());
            seal(&mut result);
            return result;
        }
    };
    result.observed_mean_delta = Some(observed);
    if deltas.len() < 2 {
        result.status = TrainState::Undetermined;
        result.reason = Some("paired inference requires at least two complete observations".into());
        seal(&mut result);
        return result;
    }
    let mut bootstrap_rng = SplitMix64::new(request.seed);
    let mut means = Vec::with_capacity(request.bootstrap_resamples);
    for _ in 0..request.bootstrap_resamples {
        let mut sum = 0.0;
        for _ in 0..deltas.len() {
            sum += deltas[bootstrap_rng.next_index(deltas.len())];
        }
        let mean = sum / deltas.len() as f64;
        if !mean.is_finite() {
            result.status = TrainState::Undetermined;
            result.reason = Some("bootstrap produced a non-finite mean".into());
            seal(&mut result);
            return result;
        }
        means.push(mean);
    }
    means.sort_by(f64::total_cmp);
    let lower = percentile(&means, (1.0 - request.confidence_level) / 2.0);
    let upper = percentile(&means, (1.0 + request.confidence_level) / 2.0);
    let (lower, upper) = match (lower, upper) {
        (Some(lower), Some(upper)) => (lower, upper),
        _ => {
            result.status = TrainState::Undetermined;
            result.reason = Some("bootstrap percentile endpoints are unavailable".into());
            seal(&mut result);
            return result;
        }
    };
    result.bootstrap_ci = Some(ConfidenceInterval {
        lower,
        upper,
        confidence_level: request.confidence_level,
        method: "paired_percentile_bootstrap_linear".into(),
    });
    let mut permutation_rng = SplitMix64::new(permutation_seed);
    let mut extreme = 0usize;
    for _ in 0..request.permutations {
        let mut sum = 0.0;
        for delta in &deltas {
            sum += if permutation_rng.next_u64() & 1 == 0 { *delta } else { -*delta };
        }
        let statistic = (sum / deltas.len() as f64).abs();
        if statistic >= observed.abs() {
            extreme += 1;
        }
    }
    result.permutation_p_value = Some((extreme + 1) as f64 / (request.permutations + 1) as f64);
    if !result.gaps.is_empty() {
        result.status = TrainState::Undetermined;
        result.reason = Some("inference uses complete pairs; incomplete observations remain explicit gaps".into());
    }
    seal(&mut result);
    result
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn next_index(&mut self, len: usize) -> usize {
        (self.next_u64() % len as u64) as usize
    }
}

fn percentile(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() || !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return None;
    }
    let position = q * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        Some(sorted[lower])
    } else {
        let fraction = position - lower as f64;
        Some(sorted[lower] + (sorted[upper] - sorted[lower]) * fraction)
    }
}
