//! Paired two-sample normal-approximation sample size.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{MeasuredInput, TrainReceipt, TrainState, SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE,
    SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST};

/// Sample-size estimator identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleSizeEstimator {
    /// Two-sided normal approximation for the mean of paired differences.
    NormalApproximationPaired,
}

/// Alternative-tail identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Alternative {
    /// Two-sided test.
    TwoSided,
}

/// Request for paired sample-size planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedSampleSizeRequest {
    /// Measured standard deviation of paired differences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_pair: Option<MeasuredInput<f64>>,
    /// Measured chapter-level standard deviation; converted to `sd_pair` in Rust.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_chapter: Option<MeasuredInput<f64>>,
    /// Minimum detectable absolute mean paired difference.
    pub mde: f64,
    /// Two-sided significance level.
    pub alpha: f64,
    /// Desired power.
    pub power: f64,
    /// Explicit estimator.
    pub estimator: SampleSizeEstimator,
    /// Explicit alternative.
    pub alternative: Alternative,
}

/// Sample-size result with partial quantiles retained when variance is absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairedSampleSizeResult {
    /// Result schema id.
    pub schema: String,
    /// Computation state.
    pub status: TrainState,
    /// Required number of pairs when determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_pairs: Option<u64>,
    /// Unrounded normal-approximation sample size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous_n: Option<f64>,
    /// Standard deviation of paired differences used by the formula.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_pair_used: Option<f64>,
    /// How `sd_pair_used` was obtained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_pair_derivation: Option<String>,
    /// Normal quantile at `1 - alpha/2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_alpha: Option<f64>,
    /// Normal quantile at `power`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_power: Option<f64>,
    /// Reason when not ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for PairedSampleSizeResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute a paired sample size without substituting a variance default.
pub fn evaluate_paired_sample_size(request: &PairedSampleSizeRequest) -> PairedSampleSizeResult {
    let input_sources = request.sd_pair.iter().chain(request.sd_chapter.iter())
        .filter_map(|input| input.source.clone()).collect();
    let mut result = PairedSampleSizeResult {
        schema: SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE.into(),
        status: TrainState::Ready,
        n_pairs: None,
        continuous_n: None,
        sd_pair_used: None,
        sd_pair_derivation: None,
        z_alpha: None,
        z_power: None,
        reason: None,
        receipt: TrainReceipt::new(
            "train.paired_sample_size",
            SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST,
            SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE,
            request,
            vec!["train_paired_sample_size".into()],
            vec!["normal_quantile_acklam".into(), "ceil".into()],
            json!({
                "estimator": request.estimator,
                "alternative": request.alternative,
                "mde": request.mde,
                "alpha": request.alpha,
                "power": request.power,
                "sd_pair": request.sd_pair,
                "sd_chapter": request.sd_chapter,
            }),
            input_sources,
        ),
    };
    if !request.mde.is_finite() || request.mde <= 0.0 {
        return undetermined(&mut result, "mde must be a positive finite number".into());
    }
    if !request.alpha.is_finite() || !(0.0..1.0).contains(&request.alpha) {
        return undetermined(&mut result, "alpha must be in (0,1)".into());
    }
    if !request.power.is_finite() || !(0.0..1.0).contains(&request.power) {
        return undetermined(&mut result, "power must be in (0,1)".into());
    }
    let Some(z_alpha) = normal_quantile(1.0 - request.alpha / 2.0) else {
        return undetermined(&mut result, "alpha does not yield a finite normal quantile".into());
    };
    let Some(z_power) = normal_quantile(request.power) else {
        return undetermined(&mut result, "power does not yield a finite normal quantile".into());
    };
    result.z_alpha = Some(z_alpha);
    result.z_power = Some(z_power);
    let sd_pair = match (&request.sd_pair, &request.sd_chapter) {
        (Some(_), Some(_)) => {
            return undetermined(&mut result, "supply exactly one of sd_pair or sd_chapter".into());
        }
        (Some(input), None) => {
            result.sd_pair_derivation = Some("measured_sd_pair".into());
            let Some(value) = input.value else {
                result.status = input.state();
                result.reason = input.reason();
                seal(&mut result);
                return result;
            };
            value
        }
        (None, Some(input)) => {
            result.sd_pair_derivation = Some("sd_chapter_times_sqrt_2".into());
            result.receipt.formulas.push("train_sd_pair_from_sd_chapter".into());
            let Some(value) = input.value else {
                result.status = input.state();
                result.reason = input.reason();
                seal(&mut result);
                return result;
            };
            if !value.is_finite() || value < 0.0 {
                return undetermined(&mut result, "sd_chapter must be a finite nonnegative measurement".into());
            }
            match atlas_compute::eval_finite_scalar(
                "train_sd_pair_from_sd_chapter",
                &[atlas_formula::Value::Scalar(value)],
            ) {
                Ok(value) => value,
                Err(error) => return undetermined(&mut result, error.to_string()),
            }
        }
        (None, None) => {
            result.status = TrainState::Missing;
            result.reason = Some("supply measured sd_pair or sd_chapter; no variance default is applied".into());
            seal(&mut result);
            return result;
        }
    };
    result.sd_pair_used = Some(sd_pair);
    if !sd_pair.is_finite() || sd_pair < 0.0 {
        return undetermined(&mut result, "sd_pair must be a finite nonnegative measurement".into());
    }
    if sd_pair == 0.0 {
        result.continuous_n = Some(0.0);
        return undetermined(&mut result, "sd_pair is zero; the normal approximation is degenerate and no variance fallback is applied".into());
    }
    let continuous_n = match atlas_compute::eval_finite_scalar(
        "train_paired_sample_size",
        &[
            atlas_formula::Value::Scalar(sd_pair),
            atlas_formula::Value::Scalar(request.mde),
            atlas_formula::Value::Scalar(z_alpha),
            atlas_formula::Value::Scalar(z_power),
        ],
    ) {
        Ok(value) => value,
        Err(error) => return undetermined(&mut result, error.to_string()),
    };
    result.continuous_n = Some(continuous_n);
    if continuous_n < 0.0 || continuous_n > u64::MAX as f64 {
        return undetermined(&mut result, "computed sample size is outside the u64 range".into());
    }
    result.n_pairs = Some(continuous_n.ceil() as u64);
    seal(&mut result);
    result
}

fn undetermined(result: &mut PairedSampleSizeResult, reason: String) -> PairedSampleSizeResult {
    result.status = TrainState::Undetermined;
    result.reason = Some(reason);
    seal(result);
    result.clone()
}

pub(crate) fn normal_quantile(p: f64) -> Option<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return None;
    }
    const A: [f64; 6] = [
        -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
        1.383577518672690e2, -3.066479806614716e1, 2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
        6.680131188771972e1, -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
        -2.549732539343734, 4.374664141464968, 2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
        3.754408661907416,
    ];
    let low = 0.02425;
    let high = 1.0 - low;
    let value = if p < low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    value.is_finite().then_some(value)
}
