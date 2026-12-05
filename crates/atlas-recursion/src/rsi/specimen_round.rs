//! Select experiments from a budgeted, forecast-only window.
//!
//! A development round can consume the previous round's verified policy and measured
//! child. The external producer supplies candidates and executes the proposed branches.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::specimen_lab::digest;

pub mod feedback;
pub mod instrument;
pub(crate) mod instrument_dag;
pub(crate) mod instrument_measure;
pub mod instrument_recompute;
pub mod instrument_standard;
#[cfg(test)]
mod tests;

/// Schema id of a round request: the forecast windows and the policy they are scored under.
pub const SCHEMA_ROUND_REQUEST: &str = "atlas.specimen_round_request/1";
/// Schema id of a proposed round: the branches selected from one committed window.
pub const SCHEMA_ROUND: &str = "atlas.specimen_round/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
/// Lifecycle stage of a round; it fixes whether a measured child must be carried forward.
pub enum Stage {
    /// A round inside the development lineage; from the second round on it must carry the previous measured feedback.
    Development,
    /// A round outside the development lineage; it opens without prior feedback.
    Frozen,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
/// Study, lineage, checkpoint and index that identify the round this request opens.
pub struct RoundFrame {
    /// Study name; nonempty and shared by every round of the study.
    pub study: String,
    /// Lineage name; consecutive rounds of one lineage must consume the previous round's measured child checkpoint.
    pub lineage: String,
    /// Checkpoint the round starts from.
    pub checkpoint: String,
    /// One-based round index within the study; zero is rejected.
    pub round: u64,
    /// Lifecycle stage, which decides whether prior feedback is required.
    pub stage: Stage,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Strategy utility and layout distribution carried from one round into the next.
pub struct Policy {
    /// Nonnegative weight per candidate layout; at least one weight is positive.
    pub layout_weights: BTreeMap<String, f64>,
    /// Accumulated utility per strategy id; the keys must equal the strategy ids of the request.
    pub instrument_utility: BTreeMap<String, f64>,
}

/// A missing score name selects the first candidate in the declared order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Strategy {
    /// Strategy name, unique within the request and matched against the policy utilities.
    pub id: String,
    /// Estimate name the strategy ranks candidates by; absent selects the first candidate in declared order.
    pub score: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// One candidate branch of a forecast window, with the layout it belongs to.
pub struct Candidate {
    /// Candidate identity, unique across both windows of one request.
    pub id: String,
    /// Layout group the candidate is drawn from; must be a declared layout weight key.
    pub layout: String,
    /// Only estimates available before committing the round. An absent estimate is missing.
    pub scores: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Candidate pool together with the budget the caller grants it.
pub struct Window {
    /// Largest number of candidates this window may hold.
    pub budget: usize,
    /// Ordered candidate branches; declared order breaks ties and sizes the window.
    pub candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Thresholds that decide acquisition, retention and counterexample status for this round.
pub struct Caliber {
    /// Smallest parent old-task mass that counts as acquired; must lie in the half-open interval (0, 1].
    pub minimum_old_parent_mass: f64,
    /// Allowed old-task loss increase, in nats, before retention counts as broken.
    pub retention_band_nats: f64,
    /// Cost charged per nat of old-task loss measured beyond the retention band.
    pub retention_cost: f64,
    /// Layout weight added when a certified counterexample is measured.
    pub counterexample_weight: f64,
    /// Caller-declared absolute error bound of each independently measured log mass.
    pub log_mass_error_nats: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Forecast-only input of one round: the windows, the policy and the caliber it is scored with.
pub struct RoundRequest {
    /// Schema id this request is written under; equals SCHEMA_ROUND_REQUEST.
    pub schema: String,
    /// Study, lineage, checkpoint and index the request opens.
    pub frame: RoundFrame,
    /// Strategy utility and layout distribution applied to this window.
    pub policy: Policy,
    /// Digest of the previous round feedback; required exactly for development rounds after the first.
    pub prior_feedback: Option<String>,
    /// Order breaks utility ties. Each named strategy uses the same calibration window.
    pub strategies: Vec<Strategy>,
    /// Estimate name used to select the challenge candidate; absent selects the first challenge in declared order.
    pub challenge_score: Option<String>,
    /// Calibration window the per-strategy probes are selected from.
    pub calibration: Window,
    /// Challenge window the held-out challenge candidate is selected from.
    pub challenges: Window,
    /// Thresholds this round is scored against.
    pub caliber: Caliber,
    /// Receipt for the estimates supplied by the caller.
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
/// Branches the round commits to, with the size of the windows they were drawn from.
pub struct Choice {
    /// Strategy whose probe the round commits to; absent when no strategy had a usable estimate.
    pub instrument: Option<String>,
    /// Committed calibration probe per strategy id; an absent probe means the strategy could not be scored.
    pub probes: BTreeMap<String, Option<String>>,
    /// Committed challenge candidate identity.
    pub challenge: Option<String>,
    /// Number of candidates the calibration window supplied.
    pub calibration_candidates: usize,
    /// Number of candidates the challenge window supplied.
    pub challenge_candidates: usize,
    /// Number of supplied scalar estimates, including those used before selecting a branch.
    pub supplied_scores: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Committed round: the request it answers, the branches it selects and the digests that bind them.
pub struct SpecimenRound {
    /// Schema id this round is written under; equals SCHEMA_ROUND.
    pub schema: String,
    /// Request the round answers, carried verbatim so the round can be recomputed.
    pub request: RoundRequest,
    /// Branches the round commits to.
    pub value: Choice,
    /// Digest of the policy the round was scored under.
    pub reference: String,
    /// Caliber copied from the request, so later comparison inherits the same thresholds.
    pub uncertainty: Caliber,
    /// Receipt for the estimates supplied by the caller.
    pub provenance: String,
    /// Who issued the round; a proposal carries no execution authority.
    pub authority: String,
    /// The receipt of the standing instrument gate for the instrument this round uses.
    /// Absent means the round was opened without a certified instrument: the effect
    /// claim it produces carries no instrument backing, and that must stay visible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument_certificate: Option<instrument::InstrumentCertificate>,
    /// Digest of this round with the field cleared, covering everything the round commits to.
    pub report_digest: String,
}

fn select(window: &Window, score: Option<&str>) -> Option<String> {
    let Some(score) = score else {
        return window.candidates.first().map(|c| c.id.clone());
    };
    // max_by keeps the last tie. Reverse the ordered window so equal estimates
    // keep the earlier candidate; missing estimates never enter the comparison.
    window
        .candidates
        .iter()
        .rev()
        .filter_map(|c| c.scores.get(score).map(|value| (value, &c.id)))
        .max_by(|a, b| f64::partial_cmp(a.0, b.0).expect("finite candidate scores"))
        .map(|(_, id)| id.clone())
}

fn best_strategy(
    request: &RoundRequest,
    policy: &Policy,
    eligible: impl Fn(&str) -> bool,
) -> Option<String> {
    request
        .strategies
        .iter()
        .rev()
        .filter(|rule| eligible(&rule.id))
        .max_by(|a, b| {
            policy.instrument_utility[&a.id]
                .partial_cmp(&policy.instrument_utility[&b.id])
                .expect("finite strategy utilities")
        })
        .map(|rule| rule.id.clone())
}

fn local_round(
    request: &RoundRequest,
    certificate: Option<&instrument::InstrumentCertificate>,
) -> Result<SpecimenRound, String> {
    // The certificate is enforced here, not only at proposal time, so that the
    // recomputation kernel refuses a round carrying a broken receipt. That is what
    // makes the receipt auditable: atlas check recomputes the round and inherits the
    // refusal.
    if let Some(certificate) = certificate {
        let problems = instrument::certificate_violations_against(certificate);
        if !problems.is_empty() {
            return Err(format!(
                "the measurement instrument certificate is invalid: {}",
                problems.join("; ")
            ));
        }
    }
    let frame = &request.frame;
    if request.schema != SCHEMA_ROUND_REQUEST
        || frame.round == 0
        || [
            &frame.study,
            &frame.lineage,
            &frame.checkpoint,
            &request.provenance,
        ]
        .into_iter()
        .any(|id| id.trim().is_empty())
        || request.prior_feedback.is_some()
            != (frame.stage == Stage::Development && frame.round > 1)
    {
        return Err("round requires a named study, lineage, checkpoint, estimate receipt and linked development history".into());
    }
    let caliber = &request.caliber;
    if ![
        caliber.minimum_old_parent_mass,
        caliber.retention_band_nats,
        caliber.retention_cost,
        caliber.counterexample_weight,
        2.0 * caliber.log_mass_error_nats,
    ]
    .into_iter()
    .all(|x| x.is_finite() && x >= 0.0)
        || caliber.minimum_old_parent_mass == 0.0
        || caliber.minimum_old_parent_mass > 1.0
    {
        return Err(
            "round requires a positive parent mass threshold and finite nonnegative caliber".into(),
        );
    }
    let policy = &request.policy;
    let strategy_ids: BTreeSet<_> = request.strategies.iter().map(|s| s.id.as_str()).collect();
    if strategy_ids.len() != request.strategies.len()
        || strategy_ids.contains("")
        || strategy_ids
            != policy
                .instrument_utility
                .keys()
                .map(String::as_str)
                .collect()
        || policy.instrument_utility.values().any(|x| !x.is_finite())
        || policy
            .layout_weights
            .iter()
            .any(|(group, weight)| group.is_empty() || !weight.is_finite() || *weight < 0.0)
        || !policy.layout_weights.values().any(|weight| *weight > 0.0)
    {
        return Err("policy must name each strategy and declare a nonnegative layout distribution with positive mass".into());
    }
    let mut ids = BTreeSet::new();
    let mut supplied_scores = 0;
    for window in [&request.calibration, &request.challenges] {
        if window.candidates.len() > window.budget {
            return Err("candidate window exceeds its declared budget".into());
        }
        for row in &window.candidates {
            if row.id.is_empty()
                || !ids.insert(&row.id)
                || !policy.layout_weights.contains_key(&row.layout)
                || row
                    .scores
                    .iter()
                    .any(|(key, score)| key.is_empty() || !score.is_finite())
            {
                return Err(format!("invalid or repeated candidate `{}`", row.id));
            }
            supplied_scores += row.scores.len();
        }
    }
    let probes: BTreeMap<_, _> = request
        .strategies
        .iter()
        .map(|rule| {
            (
                rule.id.clone(),
                select(&request.calibration, rule.score.as_deref()),
            )
        })
        .collect();
    let mut report = SpecimenRound {
        schema: SCHEMA_ROUND.into(),
        request: request.clone(),
        value: Choice {
            instrument: best_strategy(request, policy, |id| probes[id].is_some()),
            probes,
            challenge: select(&request.challenges, request.challenge_score.as_deref()),
            calibration_candidates: request.calibration.candidates.len(),
            challenge_candidates: request.challenges.candidates.len(),
            supplied_scores,
        },
        reference: digest(policy)?,
        uncertainty: caliber.clone(),
        provenance: request.provenance.clone(),
        authority: "proposal".into(),
        instrument_certificate: certificate.cloned(),
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

/// Bind the next round to the prior measured result. A new lineage can reuse the
/// instrument policy, while consecutive rounds of one lineage must use its child.
pub fn propose(
    request: &RoundRequest,
    prior: Option<&feedback::RoundFeedback>,
) -> Result<SpecimenRound, String> {
    propose_with_certificate(request, prior, None)
}

/// Propose a round whose measurement instrument has passed the standing F3 calibration
/// standard. A certificate the gate refused is refused here too: a broken instrument
/// must not open a round whose effect claim it will produce. The receipt travels with
/// the round and is covered by the round digest, so it can be audited later.
pub fn propose_certified(
    request: &RoundRequest,
    prior: Option<&feedback::RoundFeedback>,
    certificate: &instrument::InstrumentCertificate,
) -> Result<SpecimenRound, String> {
    propose_with_certificate(request, prior, Some(certificate))
}

fn propose_with_certificate(
    request: &RoundRequest,
    prior: Option<&feedback::RoundFeedback>,
    certificate: Option<&instrument::InstrumentCertificate>,
) -> Result<SpecimenRound, String> {
    match (&request.prior_feedback, prior) {
        (None, None) => (),
        (Some(reference), Some(prior)) => {
            let previous = &prior.proposal.request.frame;
            let frame = &request.frame;
            if reference != &prior.report_digest
                || previous.study != frame.study
                || previous.round.checked_add(1) != Some(frame.round)
                || prior.proposal.request.strategies != request.strategies
                || prior.proposal.request.caliber != request.caliber
                || prior.value.next_policy.as_ref() != Some(&request.policy)
                || (previous.lineage == frame.lineage
                    && prior.value.next_checkpoint.as_ref() != Some(&frame.checkpoint))
            {
                return Err(
                    "round does not continue the named feedback policy and measured lineage".into(),
                );
            }
            feedback::verify(prior)?;
        }
        _ => {
            return Err(
                "supply the previous feedback artifact at the prior port when referenced".into(),
            )
        }
    }
    local_round(request, certificate)
}

fn verify(report: &SpecimenRound) -> Result<(), String> {
    if local_round(&report.request, report.instrument_certificate.as_ref())? != *report {
        return Err("round choices or digest differ from the supplied forecast window".into());
    }
    Ok(())
}

/// Recompute the round from its own request and report every mismatch.
/// An empty vector means the committed branches and digest are reproducible from the request.
pub fn violations(report: &SpecimenRound) -> Vec<String> {
    verify(report).err().into_iter().collect()
}
