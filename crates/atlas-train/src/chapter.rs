//! Chapter-level paired mean, sample variance, and effect size.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;

use crate::observation::{read_delta, sources};
use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, EvidenceRef, PairedObservation, TrainReceipt, TrainState,
    SCHEMA_TRAIN_CHAPTER_EFFECTS, SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST};

/// Effect-size estimator identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EffectEstimator {
    /// Mean paired difference divided by the sample standard deviation of differences.
    PairedCohensDz,
}

/// Request for chapter-level paired effects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChapterEffectsRequest {
    /// Ordered chapter pairs.
    pub chapters: Vec<PairedObservation>,
    /// Explicit effect-size estimator.
    pub estimator: EffectEstimator,
    /// Unit shared by both arms.
    pub unit: String,
}

/// One chapter's retained paired contrast.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChapterDelta {
    /// Chapter identity.
    pub id: String,
    /// Baseline value when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<f64>,
    /// Arm value when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<f64>,
    /// Arm minus baseline when determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Per-chapter state.
    pub status: TrainState,
    /// Per-chapter reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Baseline provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_source: Option<EvidenceRef>,
    /// Arm provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_source: Option<EvidenceRef>,
}

/// Chapter-level aggregate with missing chapters retained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChapterEffectsResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Estimator used for the aggregate.
    pub estimator: EffectEstimator,
    /// Variance divisor correction.
    pub ddof: u32,
    /// Unit shared by both arms.
    pub unit: String,
    /// Number of complete chapter pairs.
    pub n_observed: usize,
    /// Number of incomplete chapter pairs.
    pub n_missing: usize,
    /// Mean paired difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_delta: Option<f64>,
    /// Sample variance of paired differences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_delta: Option<f64>,
    /// Sample standard deviation of paired differences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_delta: Option<f64>,
    /// Paired Cohen's dz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_size: Option<f64>,
    /// Per-chapter contrasts and gaps.
    pub chapters: Vec<ChapterDelta>,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for ChapterEffectsResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute chapter-level paired statistics without imputing missing chapters.
pub fn evaluate_chapter_effects(request: &ChapterEffectsRequest) -> ChapterEffectsResult {
    let input_sources = request.chapters.iter().flat_map(sources).collect();
    let mut result = ChapterEffectsResult {
        schema: SCHEMA_TRAIN_CHAPTER_EFFECTS.into(),
        status: TrainState::Ready,
        estimator: request.estimator,
        ddof: 1,
        unit: request.unit.clone(),
        n_observed: 0,
        n_missing: 0,
        mean_delta: None,
        variance_delta: None,
        sd_delta: None,
        effect_size: None,
        chapters: Vec::new(),
        reason: None,
        receipt: TrainReceipt::new(
            "train.chapter_effects",
            SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST,
            SCHEMA_TRAIN_CHAPTER_EFFECTS,
            request,
            vec![
                "train_mean".into(),
                "train_variance_from_centered_ss".into(),
                "scalar_sqrt".into(),
                "train_effect_size".into(),
            ],
            vec!["two_pass_centered_sum_squares".into()],
            json!({
                "estimator": request.estimator,
                "ddof": 1,
                "unit": request.unit,
                "n_requested": request.chapters.len(),
            }),
            input_sources,
        ),
    };
    let mut ids = BTreeSet::new();
    for chapter in &request.chapters {
        if !ids.insert(chapter.id.as_str()) {
            result.status = TrainState::Undetermined;
            result.reason = Some(format!("duplicate chapter id `{}`", chapter.id));
            seal(&mut result);
            return result;
        }
    }
    if request.chapters.is_empty() {
        result.status = TrainState::Missing;
        result.reason = Some("no chapter observations were supplied".into());
        seal(&mut result);
        return result;
    }
    let mut deltas = Vec::new();
    let mut states = Vec::new();
    for chapter in &request.chapters {
        let reading = read_delta(chapter);
        if let Some(delta) = reading.delta {
            deltas.push(delta);
        }
        states.push(reading.status);
        result.chapters.push(ChapterDelta {
            id: chapter.id.clone(),
            baseline: chapter.baseline.value,
            arm: chapter.arm.value,
            delta: reading.delta,
            status: reading.status,
            reason: reading.reason,
            baseline_source: chapter.baseline.source.clone(),
            arm_source: chapter.arm.source.clone(),
        });
    }
    result.n_observed = deltas.len();
    result.n_missing = request.chapters.len() - deltas.len();
    if deltas.is_empty() {
        result.status = aggregate_status(states);
        result.reason = Some("no complete chapter pair was observed".into());
        seal(&mut result);
        return result;
    }
    let mean = match atlas_compute::eval_finite_scalar(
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
    result.mean_delta = Some(mean);
    if deltas.len() == 1 {
        result.status = TrainState::Undetermined;
        result.reason = Some("sample variance and effect size require at least two complete chapter pairs".into());
        seal(&mut result);
        return result;
    }
    let centered_ss = deltas.iter().map(|delta| (delta - mean).powi(2)).sum::<f64>();
    if !centered_ss.is_finite() {
        result.status = TrainState::Undetermined;
        result.reason = Some("centered sum of squares is not finite".into());
        seal(&mut result);
        return result;
    }
    let variance = match atlas_compute::eval_finite_scalar(
        "train_variance_from_centered_ss",
        &[
            atlas_formula::Value::Scalar(centered_ss),
            atlas_formula::Value::Scalar(deltas.len() as f64),
            atlas_formula::Value::Scalar(1.0),
        ],
    ) {
        Ok(value) => value,
        Err(error) => {
            result.status = TrainState::Undetermined;
            result.reason = Some(error.to_string());
            seal(&mut result);
            return result;
        }
    };
    let sd = match atlas_compute::eval_finite_scalar(
        "scalar_sqrt",
        &[atlas_formula::Value::Scalar(variance)],
    ) {
        Ok(value) => value,
        Err(error) => {
            result.status = TrainState::Undetermined;
            result.reason = Some(error.to_string());
            seal(&mut result);
            return result;
        }
    };
    result.variance_delta = Some(variance);
    result.sd_delta = Some(sd);
    if sd == 0.0 {
        result.status = TrainState::Undetermined;
        result.reason = Some("effect size is undefined when the paired-difference standard deviation is zero".into());
    } else {
        match atlas_compute::eval_finite_scalar(
            "train_effect_size",
            &[
                atlas_formula::Value::Scalar(mean),
                atlas_formula::Value::Scalar(sd),
            ],
        ) {
            Ok(value) => result.effect_size = Some(value),
            Err(error) => {
                result.status = TrainState::Undetermined;
                result.reason = Some(error.to_string());
            }
        }
    }
    if result.status == TrainState::Ready {
        result.status = if result.n_missing > 0 {
            TrainState::Undetermined
        } else {
            aggregate_status(states)
        };
        if result.status != TrainState::Ready {
            result.reason = Some("statistics use complete chapter pairs; incomplete chapters remain explicit gaps".into());
        }
    }
    seal(&mut result);
    result
}
