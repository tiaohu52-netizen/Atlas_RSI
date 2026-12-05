//! Match a measured child to a finite-step proposal and derive a follow-up from the observed state.

use readout::{finite_row, probe_nll, probes, within_band, ReadoutStep};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Finite-step arithmetic for frozen affine readouts.
pub mod readout;

/// Measured child input to the feedback operation.
pub const SCHEMA_DYNAMIC_FEEDBACK_REQUEST: &str = "atlas.dynamic_feedback_request/1";
/// Replayable result of pairing a proposal and a measured child.
pub const SCHEMA_DYNAMIC_FEEDBACK: &str = "atlas.dynamic_feedback/1";
/// Public observation consumer.
pub const OP_DYNAMIC_FEEDBACK: &str = "recursion.dynamic_feedback";
const PROPOSAL_AUTHORITY: &str = "proposal";

/// One probe's actual child logits in the proposal's declared frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChildReading {
    /// The same probe identity used in the proposal.
    pub id: String,
    /// Raw observed logits, in the same action order as the proposal.
    pub logits: Vec<f64>,
}

/// Measurements returned by an external executor after evaluating a proposed step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DynamicFeedbackRequest {
    /// Must equal [`SCHEMA_DYNAMIC_FEEDBACK_REQUEST`].
    pub schema: String,
    /// The proposal actually evaluated by the executor.
    pub proposal_digest: String,
    /// The frozen encoder and readout coordinates used for this observation.
    pub frame: String,
    /// The source checkpoint of the evaluated update.
    pub parent_checkpoint: String,
    /// The measured child checkpoint.
    pub child_checkpoint: String,
    /// The line coordinate actually evaluated.
    pub applied_step: f64,
    /// Observed target and old probe logits. Missing probes can be supplied in a later call.
    pub readings: Vec<ChildReading>,
    /// Maximum number of additional limiting probes to protect in the follow-up proposal.
    pub additional_anchor_budget: usize,
    /// Evidence reference for the child measurements.
    pub provenance: String,
}

/// Measurement comparison at one probe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeComparison {
    /// Probe identity.
    pub id: String,
    /// Negative log probability calculated from the child logits, in nats.
    pub observed_nll: f64,
    /// Largest absolute difference from the predicted logits.
    pub max_logit_error: f64,
    /// Observed increase in NLL from the original old-task reference, in nats.
    pub old_loss: Option<f64>,
    /// Whether that old loss plus its declared error fits the retention band.
    pub old_loss_within_band: Option<bool>,
}

/// Evidence disposition at the supplied child, independent of transport status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackStatus {
    /// A supplied reading exceeded the declared forecast tolerance.
    ForecastMismatch,
    /// At least one declared probe is missing from the receipt.
    Missing,
    /// All probes were measured, but the retention and gain conditions were not both resolved.
    Unresolved,
    /// Supplied measurements agree with the forecast, and resolve retention and target gain.
    ConsistentWithForecast,
}

/// Measurements that can resolve gaps in the paired evidence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservationNeed {
    /// Collect the missing logits at the declared child checkpoint.
    ChildLogits {
        /// Probe identities whose child logits are still missing.
        probes: Vec<String>,
    },
    /// Capture the input to the readout and its logits at both checkpoints.
    /// These observations can distinguish a changed feature from an affine forecast error.
    ReadoutPair {
        /// Probe identities whose readout input and logits must both be captured.
        probes: Vec<String>,
    },
}

/// Comparison and next-round decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FeedbackReading {
    /// State of the paired evidence.
    pub status: FeedbackStatus,
    /// Comparisons for the supplied probes, in proposal order.
    pub probes: Vec<ProbeComparison>,
    /// Probe identities still needed to compare the entire proposal.
    pub missing_probes: Vec<String>,
    /// Follow-up measurements bound to the checkpoints in this report.
    pub next_observations: Vec<ObservationNeed>,
    /// Gain in target log probability relative to this step's parent, in nats.
    pub observed_gain_nats: Option<f64>,
    /// Additional fixed anchors selected by smallest measured slack to the original band.
    pub added_anchors: Vec<String>,
    /// Recalculated proposal from the measured checkpoint, when one or more anchors were added.
    pub next: Option<ReadoutStep>,
}

/// Replayable pairing of a prior proposal and a caller-supplied child observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DynamicFeedback {
    /// Must equal [`SCHEMA_DYNAMIC_FEEDBACK`].
    pub schema: String,
    /// Proposal committed before receiving these observations.
    pub proposal: ReadoutStep,
    /// Caller-supplied observation.
    pub request: DynamicFeedbackRequest,
    /// Comparison and follow-up reading.
    pub value: FeedbackReading,
    /// Digest of the prior proposal used as the comparison reference.
    pub reference: String,
    /// Numerical comparison bounds supplied by the original request.
    pub uncertainty: readout::ReadoutCaliber,
    /// Source of the observed logits.
    pub provenance: String,
    /// Authority of the follow-up direction.
    pub authority: String,
    /// Digest of the typed report with this field cleared.
    pub report_digest: String,
}

fn digest(value: &impl Serialize) -> Result<String, String> {
    serde_json::to_vec(value)
        .map(|bytes| atlas_digest::sha256_prefixed(&bytes))
        .map_err(|err| err.to_string())
}

fn bind<'a>(
    proposal: &ReadoutStep,
    request: &'a DynamicFeedbackRequest,
) -> Result<BTreeMap<&'a str, &'a [f64]>, String> {
    if request.schema != SCHEMA_DYNAMIC_FEEDBACK_REQUEST
        || request.proposal_digest != proposal.proposal_digest
        || request.parent_checkpoint != proposal.request.checkpoint
        || request.frame != proposal.request.frame
        || request.child_checkpoint == request.parent_checkpoint
        || request.child_checkpoint.trim().is_empty()
        || request.provenance.trim().is_empty()
        || proposal.value.step != Some(request.applied_step)
    {
        return Err("observation must bind the evaluated proposal, frame, step and distinct child checkpoint".into());
    }
    let mut measured = BTreeMap::new();
    for row in &request.readings {
        if !probes(&proposal.request).any(|probe| probe.id == row.id)
            || !finite_row(&row.logits, proposal.request.target.logits.len())
            || measured
                .insert(row.id.as_str(), row.logits.as_slice())
                .is_some()
        {
            return Err(format!(
                "unknown, repeated or malformed child probe `{}`",
                row.id
            ));
        }
    }
    Ok(measured)
}

fn compare(
    proposal: &ReadoutStep,
    request: &DynamicFeedbackRequest,
) -> Result<FeedbackReading, String> {
    let measured = bind(proposal, request)?;
    let parent = &proposal.request;
    let error_bound = parent.caliber.loss_error_bound;
    let mut rows = Vec::new();
    let mut missing = Vec::new();
    let mut gain = None;
    for (index, (probe, forecast)) in probes(parent).zip(&proposal.value.forecast).enumerate() {
        let Some(logits) = measured.get(probe.id.as_str()) else {
            missing.push(probe.id.clone());
            continue;
        };
        let observed_nll = probe_nll(logits, &probe.answer)?;
        let max_logit_error = logits
            .iter()
            .zip(&forecast.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if !max_logit_error.is_finite() {
            return Err(format!(
                "nonfinite comparison for child probe `{}`",
                probe.id
            ));
        }
        let old = if index == 0 {
            gain = Some(probe_nll(&probe.logits, &probe.answer)? - observed_nll);
            None
        } else {
            let anchor = &parent.anchors[index - 1];
            let reference = probe_nll(&anchor.reference_logits, &probe.answer)?;
            Some((
                observed_nll - reference,
                within_band(observed_nll, reference, anchor, error_bound),
            ))
        };
        rows.push(ProbeComparison {
            id: probe.id.clone(),
            observed_nll,
            max_logit_error,
            old_loss: old.map(|(loss, _)| loss),
            old_loss_within_band: old.map(|(_, within)| within),
        });
    }
    let mismatched: Vec<_> = rows
        .iter()
        .filter(|row| row.max_logit_error > parent.caliber.logit_tolerance)
        .map(|row| row.id.clone())
        .collect();
    let status = if !mismatched.is_empty() {
        FeedbackStatus::ForecastMismatch
    } else if !missing.is_empty() {
        FeedbackStatus::Missing
    } else if rows
        .iter()
        .any(|row| row.old_loss_within_band == Some(false))
        || !gain.is_some_and(|value| value > error_bound)
    {
        FeedbackStatus::Unresolved
    } else {
        FeedbackStatus::ConsistentWithForecast
    };
    let mut next_observations = Vec::new();
    if !missing.is_empty() {
        next_observations.push(ObservationNeed::ChildLogits {
            probes: missing.clone(),
        });
    }
    if !mismatched.is_empty() {
        next_observations.push(ObservationNeed::ReadoutPair { probes: mismatched });
    }
    let mut added = Vec::new();
    let mut next = None;
    if status == FeedbackStatus::ConsistentWithForecast
        && proposal.value.step == proposal.value.lower
        && request.additional_anchor_budget > 0
    {
        let mut candidates: Vec<_> = parent
            .anchors
            .iter()
            .zip(&rows[1..])
            .filter_map(|(anchor, row)| {
                let id = &anchor.probe.id;
                if proposal.value.limiting_anchors.contains(id)
                    && !parent.fixed_anchors.contains(id)
                {
                    row.old_loss.map(|loss| (id, anchor.loss_limit - loss))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        added.extend(
            candidates
                .into_iter()
                .take(request.additional_anchor_budget)
                .map(|(id, _)| id.clone()),
        );
        if !added.is_empty() {
            let mut child = parent.clone();
            child.checkpoint.clone_from(&request.child_checkpoint);
            child.provenance.clone_from(&request.provenance);
            child.fixed_anchors.extend(added.iter().cloned());
            child.direction = None;
            child.target.logits = measured[child.target.id.as_str()].to_vec();
            for anchor in &mut child.anchors {
                anchor.probe.logits = measured[anchor.probe.id.as_str()].to_vec();
            }
            next = Some(readout::propose(&child)?);
        }
    }
    Ok(FeedbackReading {
        status,
        probes: rows,
        missing_probes: missing,
        next_observations,
        observed_gain_nats: gain,
        added_anchors: added,
        next,
    })
}

/// Pair a prior result with measured logits and derive a follow-up from the actual child.
pub fn evaluate_dynamic_feedback(
    proposal: &ReadoutStep,
    request: &DynamicFeedbackRequest,
) -> Result<DynamicFeedback, String> {
    let errors = readout::violations(proposal);
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    let mut report = DynamicFeedback {
        schema: SCHEMA_DYNAMIC_FEEDBACK.into(),
        proposal: proposal.clone(),
        request: request.clone(),
        value: compare(proposal, request)?,
        reference: proposal.proposal_digest.clone(),
        uncertainty: proposal.uncertainty.clone(),
        provenance: request.provenance.clone(),
        authority: PROPOSAL_AUTHORITY.into(),
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

/// Recompute a paired result from the original proposal and supplied observation.
pub fn dynamic_feedback_violations(report: &DynamicFeedback) -> Vec<String> {
    match evaluate_dynamic_feedback(&report.proposal, &report.request) {
        Ok(replay) if replay == *report => Vec::new(),
        Ok(_) => vec!["dynamic feedback differs from its recalculated pairing".into()],
        Err(reason) => vec![reason],
    }
}

#[cfg(test)]
mod tests;
