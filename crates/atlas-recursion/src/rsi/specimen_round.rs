//! Select experiments from a budgeted, forecast-only window.
//!
//! A development round can consume the previous round's verified policy and measured
//! child. The external producer supplies candidates and executes the proposed branches.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::specimen_lab::digest;

pub mod feedback;
#[cfg(test)]
mod tests;

pub const SCHEMA_ROUND_REQUEST: &str = "atlas.specimen_round_request/1";
pub const SCHEMA_ROUND: &str = "atlas.specimen_round/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Development,
    Frozen,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RoundFrame {
    pub study: String,
    pub lineage: String,
    pub checkpoint: String,
    pub round: u64,
    pub stage: Stage,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Policy {
    pub layout_weights: BTreeMap<String, f64>,
    pub instrument_utility: BTreeMap<String, f64>,
}

/// A missing score name selects the first candidate in the declared order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Strategy {
    pub id: String,
    pub score: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Candidate {
    pub id: String,
    pub layout: String,
    /// Only estimates available before committing the round. An absent estimate is missing.
    pub scores: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Window {
    pub budget: usize,
    pub candidates: Vec<Candidate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Caliber {
    pub minimum_old_parent_mass: f64,
    pub retention_band_nats: f64,
    pub retention_cost: f64,
    pub counterexample_weight: f64,
    /// Caller-declared absolute error bound of each independently measured log mass.
    pub log_mass_error_nats: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoundRequest {
    pub schema: String,
    pub frame: RoundFrame,
    pub policy: Policy,
    pub prior_feedback: Option<String>,
    /// Order breaks utility ties. Each named strategy uses the same calibration window.
    pub strategies: Vec<Strategy>,
    pub challenge_score: Option<String>,
    pub calibration: Window,
    pub challenges: Window,
    pub caliber: Caliber,
    /// Receipt for the estimates supplied by the caller.
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Choice {
    pub instrument: Option<String>,
    pub probes: BTreeMap<String, Option<String>>,
    pub challenge: Option<String>,
    pub calibration_candidates: usize,
    pub challenge_candidates: usize,
    /// Number of supplied scalar estimates, including those used before selecting a branch.
    pub supplied_scores: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpecimenRound {
    pub schema: String,
    pub request: RoundRequest,
    pub value: Choice,
    pub reference: String,
    pub uncertainty: Caliber,
    pub provenance: String,
    pub authority: String,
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
        .max_by(|a, b| a.0.partial_cmp(&b.0).expect("finite candidate scores"))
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

fn local_round(request: &RoundRequest) -> Result<SpecimenRound, String> {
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
    local_round(request)
}

fn verify(report: &SpecimenRound) -> Result<(), String> {
    if local_round(&report.request)? != *report {
        return Err("round choices or digest differ from the supplied forecast window".into());
    }
    Ok(())
}

pub fn violations(report: &SpecimenRound) -> Vec<String> {
    verify(report).err().into_iter().collect()
}
