//! Cross-space response contrast over existing `atlas.response/1` evidence.
//!
//! The report answers a narrow question: when two spaces are matched by
//! model / task / condition / split / alpha / sign, is one response series a
//! positive amplitude rescaling of the other, or does the shape differ?
//! It never subtracts raw measurements from different spaces: the compared
//! object is the scalar response functional (NLL change), not a shared
//! coordinate. Frames may differ by design and are recorded, not erased.
//!
//! The report is evidence, not a mechanism claim. Spectra, payload geometry,
//! and text-level inference need inputs this artifact does not carry; those
//! gaps are reported in `missing`.

use std::collections::BTreeMap;

use atlas_compute::{ContextOrigin, ValueIdentity};
use atlas_core::open_enum;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::ResponseBatch;

mod compute;
mod observation;
mod readout;
mod series;
#[cfg(test)]
mod tests;
mod validate;
mod witness;

use compute::{build_contrasts, build_rank_checks, build_reference, build_transfers};
pub use observation::{ContrastObservation, ObservationWitness};
use readout::build_readouts;
use series::{build_series, direction_ambiguities, finite};
pub use witness::{
    check_witness, pointer_from_batch, Attested, PointerRead, UpstreamArtifact, WitnessCheck,
    POINTER_KEY,
};

/// Schema id for a cross-space response contrast report.
pub const SCHEMA_RESPONSE_CONTRAST: &str = "atlas.response_contrast/1";

open_enum! {
    /// Outcome of one declared contrast relation.
    pub enum ContrastOutcome {
        /// Residual stays inside the declared tolerance.
        ApproximateWithinTolerance => "approximate_within_tolerance",
        /// The declared relation is rejected by the evidence.
        EquivalenceRejected => "equivalence_rejected",
        /// The two sides cannot be matched under the declared identities.
        Incomparable => "incomparable",
        /// Not enough matched points or values to decide.
        Undetermined => "undetermined",
    }
}

/// One side of the input evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastInput {
    /// Artifact path as given to the CLI.
    pub path: String,
    /// SHA-256 of the artifact bytes.
    pub digest: String,
    /// `atlas.response/1` batch id.
    pub response_id: String,
    /// Model architecture.
    pub model_architecture: String,
    /// Model revision.
    pub model_revision: String,
    /// Model digest declared by the response batch.
    pub model_digest: String,
    /// Task objective.
    pub task_objective: String,
    /// Scored anchor.
    pub task_anchor: String,
    /// Aggregation rule.
    pub task_reduction: String,
    /// Output probe.
    pub task_output_probe: String,
    /// Metric unit.
    pub unit: String,
    /// Execution dtype.
    pub dtype: String,
    /// Execution device.
    pub device: String,
    /// Declaration seed.
    pub seed: u64,
    /// Log-probability dtype.
    pub log_prob_dtype: String,
    /// Which noise the declared repeat covers.
    #[serde(default)]
    pub repeat_noise_scope: String,
    /// How negative KL values are treated.
    #[serde(default)]
    pub negative_kl_policy: String,
    /// Space A id.
    pub space_a: String,
    /// Space A kind.
    pub kind_a: String,
    /// Space A target.
    pub target_a: String,
    /// Space A frame.
    pub frame_a: String,
    /// Space B id.
    pub space_b: String,
    /// Space B kind.
    pub kind_b: String,
    /// Space B target.
    pub target_b: String,
    /// Space B frame.
    pub frame_b: String,
}

/// Baseline reference and its repeat noise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastBaseline {
    /// Baseline id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Mean baseline NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Repeated-forward mean absolute NLL difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_nll_abs_noise: Option<f64>,
}

/// Per-text NLL change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TextDelta {
    /// Text index.
    pub index: usize,
    /// NLL change against the baseline.
    pub delta_nll: f64,
}

/// One measured point of a response series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SeriesPoint {
    /// Relative amplitude.
    pub alpha: f64,
    /// NLL change against the baseline.
    pub delta_nll: f64,
    /// Forward KL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_kl: Option<f64>,
    /// Reverse KL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_kl: Option<f64>,
    /// L2 norm of the log-probability change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_logprob_l2: Option<f64>,
    /// Imported L2 linearized estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearized: Option<f64>,
    /// Per-text NLL changes.
    #[serde(default)]
    pub per_text: Vec<TextDelta>,
}

/// Power-law fit of response magnitude against alpha.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PowerLaw {
    /// Magnitude growth exponent.
    pub exponent: f64,
    /// Fit quality; absent when the magnitude is constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    /// Number of points used.
    pub n: u64,
}

/// Deviation between measured NLL change and the imported linearized estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinearizedDeviation {
    /// Smallest signed measured / linearized ratio.
    pub min_ratio: f64,
    /// Largest signed measured / linearized ratio.
    pub max_ratio: f64,
    /// Share of points whose signs agree.
    pub sign_agreement: f64,
    /// Number of points used.
    pub n: u64,
}

/// One response series: space × direction × split × sign, ordered by alpha.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseSeries {
    /// Space id.
    pub space: String,
    /// Direction id.
    pub direction: String,
    /// Direction kind used for matching.
    pub kind: String,
    /// Split name.
    pub split: String,
    /// Step sign.
    pub sign: i8,
    /// `ready` or `partial`.
    pub status: String,
    /// Measured points ordered by alpha.
    pub points: Vec<SeriesPoint>,
    /// Magnitude growth fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth: Option<PowerLaw>,
    /// Linearized-estimate deviation summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearized: Option<LinearizedDeviation>,
    /// Texts with a negative KL diagnostic.
    #[serde(default)]
    pub negative_kl_texts: u64,
    /// Whether any non-finite value was reported.
    #[serde(default)]
    pub nonfinite: bool,
}

/// One matched point of a contrast.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastPoint {
    /// Relative amplitude.
    pub alpha: f64,
    /// Space A NLL change.
    pub a: f64,
    /// Space B NLL change.
    pub b: f64,
    /// B / A; absent when A is zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
    /// B − scale × A; absent when no finite scale was fitted.
    ///
    /// 没有 scale 就没有残差：把缺失的 scale 当 0 会把 B 本身发布成残差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
}

/// One matched contrast between two spaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastPair {
    /// Space A id.
    pub space_a: String,
    /// Space B id.
    pub space_b: String,
    /// Direction A id.
    pub direction_a: String,
    /// Direction B id.
    pub direction_b: String,
    /// Direction kind shared by both sides.
    pub kind: String,
    /// Split name.
    pub split: String,
    /// Step sign.
    pub sign: i8,
    /// Alphas present on both sides.
    pub domain: Vec<f64>,
    /// Matched points.
    pub points: Vec<ContrastPoint>,
    /// Through-origin scale `s` in `b ≈ s × a`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Centered R² of `b` around the fitted line; absent when `b` is constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    /// Max absolute residual divided by max |b|.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_relative_residual: Option<f64>,
    /// Mean sample SD across texts, space A.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_sd_a: Option<f64>,
    /// Mean sample SD across texts, space B.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_sd_b: Option<f64>,
    /// Share of per-text NLL changes with the same sign on both sides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_text_sign_agreement: Option<f64>,
    /// Relation outcome under the declared tolerance.
    pub relation_outcome: ContrastOutcome,
    /// Why the outcome is not `approximate_within_tolerance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Direction-order check at one alpha.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RankCheck {
    /// Split name.
    pub split: String,
    /// Step sign.
    pub sign: i8,
    /// Relative amplitude.
    pub alpha: f64,
    /// Direction kinds ordered by NLL change, space A.
    pub order_a: Vec<String>,
    /// Direction kinds ordered by NLL change, space B.
    pub order_b: Vec<String>,
    /// Whether both orders are identical.
    pub agrees: bool,
}

/// Fit on one split, test on another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplitTransfer {
    /// Direction kind.
    pub kind: String,
    /// Step sign.
    pub sign: i8,
    /// Split used to fit the scale.
    pub fit_split: String,
    /// Split used to test it.
    pub test_split: String,
    /// Number of points the scale was fitted on.
    pub fit_n: u64,
    /// Scale fitted on the fit split.
    pub scale: f64,
    /// Test points.
    pub points: Vec<ContrastPoint>,
    /// Max absolute test residual divided by max |b|.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_relative_residual: Option<f64>,
    /// Relation outcome on the test split.
    pub relation_outcome: ContrastOutcome,
    /// Why the outcome is not `approximate_within_tolerance`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Magnitude of a declared control direction for context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastReference {
    /// Reference direction kind.
    pub kind: String,
    /// Split name.
    pub split: String,
    /// Step sign.
    pub sign: i8,
    /// Max abs NLL change in space A.
    pub magnitude_a: f64,
    /// Max abs NLL change in space B.
    pub magnitude_b: f64,
}

/// One derived scalar this report hands to other contracts.
///
/// A contrast answer (`scale`) is an L2 derivation of registered measurements, so
/// it is addressable with a full [`ValueIdentity`]: a consumer can compare two
/// reports' readouts through `atlas.comparison/1` without re-deriving anything.
/// `identity` uses the locators the input batch already declares globally
/// (model digest, corpus token digest, task objective), so two different models
/// do not collide on a package-local name.
///
/// The readout also carries the **observation caliber** it was fitted from
/// (`measurement_context`) and where that caliber came from
/// (`context_origin`). Both are needed: identity says what was measured,
/// caliber says under which observation conditions, and origin says whether
/// that caliber is a witness or a declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastReadout {
    /// Addressable id, e.g. `scale.task.calibration.p1`.
    pub id: String,
    /// Direction kind of the source contrast.
    pub kind: String,
    /// Split of the source contrast.
    pub split: String,
    /// Step sign of the source contrast.
    pub sign: i8,
    /// Which contrast field this value is; `scale` is the fitted amplitude ratio.
    pub field: String,
    /// The derived value.
    pub value: f64,
    /// Full identity of this readout; comparability is decided on it.
    pub identity: ValueIdentity,
    /// Observation facets this reading was fitted from, in the same key naming
    /// as the worker / bundle caliber. Missing facets stay `null` — absent is
    /// not "the same as the other side", it is "not provided".
    #[serde(default)]
    pub measurement_context: Map<String, Value>,
    /// Where `measurement_context` comes from. A batch that only *declares* its
    /// observation facets reaches `declared`; without an observation block it
    /// stays `unknown`. `witness` additionally requires an upstream measurement
    /// record, which no producer writes yet.
    #[serde(default)]
    pub context_origin: ContextOrigin,
}

/// An input that could not be matched or compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IncomparableItem {
    /// What is incomparable.
    pub subject: String,
    /// Why.
    pub reason: String,
}

/// Reproducibility evidence for the contrast report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastProvenance {
    /// Entry point.
    pub generator: String,
    /// Complete argument vector.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Creation time as Unix seconds.
    pub generated_at_unix: u64,
    /// Digest binding the input and options.
    pub recipe_digest: String,
}

/// Cross-space response contrast report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseContrastReport {
    /// Schema id.
    pub schema: String,
    /// Content-derived report id.
    pub id: String,
    /// Declared relation; currently `positive_amplitude_scale_zero_intercept`.
    pub relation: String,
    /// Relative-residual tolerance in `[0, 1)`.
    pub tolerance: f64,
    /// `distinct_by_design` or `shared_frame`.
    pub frame_relation: String,
    /// Input evidence identity.
    pub input: ContrastInput,
    /// Observation caliber this report's readouts were fitted from.
    ///
    /// Absent for old artifacts; a reader must treat absence as `unknown`,
    /// never as "the same conditions as the other side".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<ContrastObservation>,
    /// Per-readout observation declarations derived from contributing records.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub readout_observations: BTreeMap<String, ContrastObservation>,
    /// Baseline references.
    #[serde(default)]
    pub baselines: Vec<ContrastBaseline>,
    /// Per-space response series.
    #[serde(default)]
    pub series: Vec<ResponseSeries>,
    /// Matched contrasts.
    #[serde(default)]
    pub contrasts: Vec<ContrastPair>,
    /// Direction-rank checks.
    #[serde(default)]
    pub rank_checks: Vec<RankCheck>,
    /// Cross-split scale transfers.
    #[serde(default)]
    pub transfers: Vec<SplitTransfer>,
    /// Declared control magnitudes.
    #[serde(default)]
    pub reference: Vec<ContrastReference>,
    /// Derived scalars this report publishes for other contracts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub readouts: Vec<ContrastReadout>,
    /// What the reported numbers do and do not estimate.
    #[serde(default)]
    pub uncertainty_scope: Vec<String>,
    /// Evidence that this report does not contain.
    #[serde(default)]
    pub missing: Vec<String>,
    /// Inputs that could not be matched.
    #[serde(default)]
    pub incomparable: Vec<IncomparableItem>,
    /// Reproducibility.
    pub provenance: ContrastProvenance,
}

/// Options supplied by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct ContrastSpec {
    /// Space A id.
    pub space_a: String,
    /// Space B id.
    pub space_b: String,
    /// Relative-residual tolerance.
    pub tolerance: f64,
    /// Optional direction kind used as a reference/control.
    pub reference_kind: Option<String>,
    /// Quantity name for emitted readouts; absent means "emit none".
    ///
    /// The name is a declaration, so the caller supplies it — Atlas does not
    /// invent a quantity for a derived fit.
    pub readout_quantity: Option<String>,
}

/// Contrast computation error.
#[derive(Debug, thiserror::Error)]
pub enum ContrastError {
    /// The request cannot be answered from this batch.
    #[error("{0}")]
    Invalid(String),
}

/// Report id 的口径：同一 `recipe_digest` ⇒ 同一 id；`sha256:` 前缀不进入 id 文本。
fn contrast_report_id(recipe_digest: &str) -> String {
    format!("response_contrast.{}", recipe_digest.trim_start_matches("sha256:"))
}

/// Compute a cross-space contrast from an existing response batch.
///
/// 观测口径只能到声明档（`declared` / `unknown`）：批次自己写了什么就是什么。
/// 要把口径接到**已核对的上游观测产物**上，用 [`contrast_responses_with`]。
pub fn contrast_responses(
    batch: &ResponseBatch,
    spec: &ContrastSpec,
    input: ContrastInput,
    provenance: ContrastProvenance,
) -> Result<ResponseContrastReport, ContrastError> {
    contrast_responses_with(batch, spec, input, provenance, None)
}

/// 同一实现，但观测口径由核对型产出决定。
///
/// `witness` 是 [`check_witness`] 的结果：
/// - [`WitnessCheck::Verified`] ⇒ 报告口径带上 `ObservationWitness`，出处 `witness`，
///   读数逐键继承（没有逐读数覆盖时）；
/// - `Conflict` / `Insufficient` ⇒ 口径**保持声明档**（不升级），核对结论原样写进
///   `missing`，让比较层继续如实停在 `undetermined` / `incomparable`；
/// - `None` ⇒ 与 [`contrast_responses`] 一致。
pub fn contrast_responses_with(
    batch: &ResponseBatch,
    spec: &ContrastSpec,
    input: ContrastInput,
    provenance: ContrastProvenance,
    witness: Option<&WitnessCheck>,
) -> Result<ResponseContrastReport, ContrastError> {
    if !spec.tolerance.is_finite() || spec.tolerance < 0.0 || spec.tolerance >= 1.0 {
        return Err(ContrastError::Invalid(
            "tolerance must be finite and in [0, 1)".to_string(),
        ));
    }
    if spec.space_a == spec.space_b {
        return Err(ContrastError::Invalid(
            "space A and space B must be different".to_string(),
        ));
    }
    let spaces: BTreeMap<&str, &super::ResponseSpace> = batch
        .spaces
        .iter()
        .map(|space| (space.id.as_str(), space))
        .collect();
    let Some(space_a) = spaces.get(spec.space_a.as_str()) else {
        return Err(ContrastError::Invalid(format!(
            "space `{}` is not declared",
            spec.space_a
        )));
    };
    let Some(space_b) = spaces.get(spec.space_b.as_str()) else {
        return Err(ContrastError::Invalid(format!(
            "space `{}` is not declared",
            spec.space_b
        )));
    };

    let mut missing = vec![
        "direction spectra / payload geometry require tensor payloads; this report compares scalar response series only".to_string(),
        "per-text bootstrap and inferential uncertainty require more texts than the artifact declares; only sample dispersion is reported".to_string(),
        "observation caliber is recorded once per batch: two splits of one batch share it, so a split-level difference in rows / eval_pos / phase is not expressed".to_string(),
    ];
    // 出处由产出路径决定：没有核对过的上游产物就不能声称见证。
    let observation = match witness {
        Some(WitnessCheck::Verified(attested)) => attested.observation.clone(),
        _ => ContrastObservation::from_declared(batch.observation.as_ref()),
    };
    let witnessed = observation.origin.is_witness();
    if !witnessed {
        missing.push(
            "no upstream measurement record backs this report's observation caliber; readouts cannot claim `witness`, so a comparison that needs witnessed conditions stops at `undetermined`"
                .to_string(),
        );
    }
    if let Some(check) = witness {
        missing.extend(check.report_lines());
    }
    let mut incomparable = Vec::new();
    let ambiguous = direction_ambiguities(batch, &spaces, &mut incomparable);
    let series = build_series(batch, &spaces, &mut missing, &mut incomparable);
    let contrasts = build_contrasts(&series, spec, &ambiguous, &mut missing, &mut incomparable);
    let rank_checks = build_rank_checks(&series, spec, &ambiguous, &mut incomparable);
    let transfers = build_transfers(&contrasts, spec.tolerance, &mut missing);
    let reference = build_reference(&series, spec, &mut missing);
    let baselines = batch
        .baselines
        .iter()
        .map(|baseline| ContrastBaseline {
            id: baseline.id.clone(),
            split: baseline.split.clone(),
            nll: finite(baseline.nll),
            repeat_nll_abs_noise: baseline
                .repeat
                .as_ref()
                .and_then(|repeat| finite(repeat.nll_abs_noise)),
        })
        .collect();
    let id = contrast_report_id(&provenance.recipe_digest);
    let mut readout_observations = BTreeMap::new();
    let readouts = build_readouts(batch, &contrasts, spec, &input, &observation,
                                  &mut readout_observations, &mut missing);

    Ok(ResponseContrastReport {
        schema: SCHEMA_RESPONSE_CONTRAST.to_string(),
        id,
        relation: "positive_amplitude_scale_zero_intercept".to_string(),
        tolerance: spec.tolerance,
        frame_relation: if space_a.frame == space_b.frame {
            "shared_frame".to_string()
        } else {
            "distinct_by_design".to_string()
        },
        input,
        observation: Some(observation),
        readout_observations,
        baselines,
        series,
        contrasts,
        rank_checks,
        transfers,
        reference,
        readouts,
        uncertainty_scope: uncertainty_scope(witnessed),
        missing,
        incomparable,
        provenance,
    })
}

fn uncertainty_scope(witnessed: bool) -> Vec<String> {
    let mut out = vec![
        "response functional is scalar NLL change; frames may differ and are not mapped".to_string(),
        "scale is fitted through the origin on matched alphas of one split".to_string(),
        "text dispersion is a sample SD across the declared texts, not a confidence interval".to_string(),
    ];
    if witnessed {
        out.push(
            "witness 只核对上游产物的摘要与它自己记录的口径；不证明那份产物执行过前向，\
             也不证明本批次的数值由它产生（数值↔产物的绑定仍需独立核对）"
                .to_string(),
        );
    }
    out
}


#[cfg(test)]
mod digest_width {
    use super::contrast_report_id;

    #[test]
    fn prefixed_recipe_digest_keeps_the_full_hex_body() {
        let recipe = format!("sha256:{}", "a".repeat(64));
        let id = contrast_report_id(&recipe);
        assert_eq!(id, format!("response_contrast.{}", "a".repeat(64)));
        assert_eq!(id.len(), "response_contrast.".len() + 64);
    }

    #[test]
    fn bare_recipe_digest_is_carried_verbatim() {
        let recipe = "0123456789abcdef";
        assert_eq!(contrast_report_id(recipe), format!("response_contrast.{}", recipe));
    }
}

