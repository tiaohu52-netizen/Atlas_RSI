//! Compare independently observed children on the same committed development case.

use super::{best_strategy, digest, Policy, SpecimenRound, Stage};
use atlas_formula::Value;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema id of an observation: independently measured children for one committed round.
pub const SCHEMA_ROUND_OBSERVATION: &str = "atlas.specimen_round_observation/1";
/// Schema id of a round feedback: the comparison and the next-round decision.
pub const SCHEMA_ROUND_FEEDBACK: &str = "atlas.specimen_round_feedback/1";

/// Log masses of the independently defined accepted sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LogMass {
    /// Log mass of the accepted old-task set, measured independently of the parent; finite and nonpositive.
    pub old: f64,
    /// Log mass of the accepted new-task set, measured independently of the parent; finite and nonpositive.
    pub new: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// One measured child branch: the probe it applies and the checkpoint it was measured at.
pub struct Branch {
    /// Probe the branch applies; absent for the baseline branch, which applies no probe.
    pub probe: Option<String>,
    /// Measured child checkpoint; must be nonempty.
    pub checkpoint: String,
    /// Log masses of the branch's two accepted sets.
    pub log_mass: LogMass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Caller-supplied measured children for one committed development round.
pub struct RoundObservation {
    /// Schema id this observation is written under; equals SCHEMA_ROUND_OBSERVATION.
    pub schema: String,
    /// Digest of the round this observation answers.
    pub proposal: String,
    /// Checkpoint the round started from; must equal the committed checkpoint.
    pub parent_checkpoint: String,
    /// Challenge candidate the round committed to; every repair branch must apply it.
    pub challenge: String,
    /// Log masses of the parent, measured independently.
    pub parent_log_mass: LogMass,
    /// Measured branch that applies no probe; absent until it is measured.
    pub baseline: Option<Branch>,
    /// Measured branches keyed by strategy id.
    pub trials: BTreeMap<String, Branch>,
    /// Measured branch that repairs the challenge; absent until it is measured.
    pub repair: Option<Branch>,
    /// Reference to the measurements, separate from the forecast receipt.
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Differences between one measured branch and the parent, in nats.
pub struct Comparison {
    /// Old-task log mass lost by the branch; positive means it retained less of the old task.
    pub old_loss_nats: f64,
    /// New-task log mass gained by the branch.
    pub new_gain_nats: f64,
    /// Absent when the parent does not resolve acquisition of the old task.
    pub utility: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Outstanding measurement that a follow-up round must supply.
pub enum Need {
    /// The baseline branch, which measures the parent without applying a probe.
    Baseline,
    /// A strategy whose calibration probe has not been measured.
    StrategyProbe {
        /// Strategy identity whose calibration probe is still missing.
        strategy: String,
    },
    /// A strategy probe already measured, but its measured child is still missing.
    Trial {
        /// Strategy identity whose measured trial child is still missing.
        strategy: String,
    },
    /// A repair branch for the challenge, after the baseline refuted retention.
    Repair {
        /// Challenge probe the repair branch must apply.
        probe: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Comparison of the measured children against the parent, with the resulting next-round decision.
pub struct Feedback {
    /// Whether the parent old-task mass clears the declared threshold within its error bound.
    pub acquired_old: bool,
    /// Baseline comparison; absent when no baseline branch was measured.
    pub baseline: Option<Comparison>,
    /// Trial comparisons keyed by strategy id.
    pub trials: BTreeMap<String, Comparison>,
    /// Repair comparison; absent when no repair branch was measured.
    pub repair: Option<Comparison>,
    /// Whether the baseline refutes retention and the repair restores it within the error bound.
    pub counterexample_certified: bool,
    /// Outstanding measurements, in the order the next round must resolve them.
    pub needs: Vec<Need>,
    /// Policy carried into the next round; absent while any need is unresolved.
    pub next_policy: Option<Policy>,
    /// Strategy selected for the next round; absent while any need is unresolved.
    pub next_instrument: Option<String>,
    /// Child checkpoint the next round must start from; absent while any need is unresolved.
    pub next_checkpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Feedback for one committed development round: the round, the observation and the recomputed decision.
pub struct RoundFeedback {
    /// Schema id this feedback is written under; equals SCHEMA_ROUND_FEEDBACK.
    pub schema: String,
    /// Round this feedback answers, carried verbatim so the feedback can be recomputed.
    pub proposal: SpecimenRound,
    /// Observation the feedback was derived from.
    pub observation: RoundObservation,
    /// Comparison and next-round decision.
    pub value: Feedback,
    /// Digest of the round used as the comparison reference.
    pub reference: String,
    /// Absolute error bound for a difference of two measured log masses.
    pub uncertainty: f64,
    /// Source of the measured children.
    pub provenance: String,
    /// Who issued the feedback; a proposal carries no execution authority.
    pub authority: String,
    /// Digest of this feedback with the field cleared.
    pub report_digest: String,
}

fn check_mass(log_mass: &LogMass) -> Result<(), String> {
    if [log_mass.old, log_mass.new]
        .into_iter()
        .all(|x| x.is_finite() && x <= 0.0)
    {
        Ok(())
    } else {
        Err("a measured log mass must be finite and nonpositive".into())
    }
}

fn compare(parent: &LogMass, child: &Branch, probe: Option<&str>) -> Result<Comparison, String> {
    if child.probe.as_deref() != probe || child.checkpoint.is_empty() {
        return Err("branch must name the committed probe and measured child checkpoint".into());
    }
    check_mass(&child.log_mass)?;
    Ok(Comparison {
        old_loss_nats: parent.old - child.log_mass.old,
        new_gain_nats: child.log_mass.new - parent.new,
        utility: None,
    })
}

fn trial_utility(row: &Comparison, band: f64, cost: f64) -> Result<f64, String> {
    let name = "specimen_retention_utility";
    let operands = [row.new_gain_nats, row.old_loss_nats, band, cost].map(Value::Scalar);
    atlas_compute::eval_finite_scalar(name, &operands)
        .map_err(|_| "retention utility is not a finite scalar".to_string())
}

/// Derive the comparison and next-round decision for a committed round from independently measured branches.
/// Refuses an observation that does not bind the committed challenge, parent or measurement source.
pub fn observe(
    proposal: &SpecimenRound,
    observation: &RoundObservation,
) -> Result<RoundFeedback, String> {
    super::verify(proposal)?;
    let request = &proposal.request;
    if observation.schema != SCHEMA_ROUND_OBSERVATION
        || request.frame.stage != Stage::Development
        || observation.proposal != proposal.report_digest
        || observation.parent_checkpoint != request.frame.checkpoint
        || proposal.value.challenge.as_ref() != Some(&observation.challenge)
        || observation.provenance.trim().is_empty()
    {
        return Err("observation must bind the committed development challenge, parent and measurement source".into());
    }
    let parent = &observation.parent_log_mass;
    check_mass(parent)?;
    let caliber = &request.caliber;
    let error = 2.0 * caliber.log_mass_error_nats;
    let band = caliber.retention_band_nats;
    let acquired_old =
        parent.old - caliber.log_mass_error_nats >= caliber.minimum_old_parent_mass.ln();
    let baseline = observation
        .baseline
        .as_ref()
        .map(|row| compare(parent, row, None))
        .transpose()?;
    let repair = observation
        .repair
        .as_ref()
        .map(|row| compare(parent, row, Some(&observation.challenge)))
        .transpose()?;
    let refutes_baseline = acquired_old
        && baseline
            .as_ref()
            .is_some_and(|row| row.old_loss_nats - error > band);
    let counterexample_certified = refutes_baseline
        && repair.as_ref().is_some_and(|row| {
            row.old_loss_nats + error <= band && row.new_gain_nats - error > 0.0
        });
    let mut needs = Vec::new();
    if baseline.is_none() {
        needs.push(Need::Baseline);
    }
    if refutes_baseline && repair.is_none() {
        needs.push(Need::Repair {
            probe: observation.challenge.clone(),
        });
    }
    let mut trials = BTreeMap::new();
    for (id, measured) in &observation.trials {
        let probe = proposal
            .value
            .probes
            .get(id)
            .and_then(Option::as_deref)
            .ok_or_else(|| format!("no committed probe for reported strategy `{id}`"))?;
        let mut row = compare(parent, measured, Some(probe))?;
        if acquired_old {
            row.utility = Some(trial_utility(&row, band, caliber.retention_cost)?);
        }
        trials.insert(id.clone(), row);
    }
    for strategy in &request.strategies {
        if proposal.value.probes[&strategy.id].is_none() {
            needs.push(Need::StrategyProbe {
                strategy: strategy.id.clone(),
            });
        } else if !trials.contains_key(&strategy.id) {
            needs.push(Need::Trial {
                strategy: strategy.id.clone(),
            });
        }
    }
    let advance = if needs.is_empty() {
        proposal.value.instrument.as_ref()
    } else {
        None
    };
    let mut next_policy = None;
    let mut next_instrument = None;
    let mut next_checkpoint = None;
    if let Some(instrument) = advance {
        let mut policy = request.policy.clone();
        for (id, trial) in &trials {
            if let Some(utility) = trial.utility {
                let total = policy
                    .instrument_utility
                    .get_mut(id)
                    .expect("committed strategy");
                *total += utility;
                if !total.is_finite() {
                    return Err(format!("nonfinite accumulated utility for `{id}`"));
                }
            }
        }
        if counterexample_certified {
            let group = request
                .challenges
                .candidates
                .iter()
                .find(|row| row.id == observation.challenge)
                .expect("committed challenge");
            let weight = policy
                .layout_weights
                .get_mut(&group.layout)
                .expect("declared layout");
            *weight += caliber.counterexample_weight;
            if !weight.is_finite() {
                return Err("nonfinite accumulated weight".into());
            }
        }
        next_instrument = best_strategy(request, &policy, |_| true);
        next_policy = Some(policy);
        next_checkpoint = Some(observation.trials[instrument].checkpoint.clone());
    }
    let mut report = RoundFeedback {
        schema: SCHEMA_ROUND_FEEDBACK.into(),
        proposal: proposal.clone(),
        observation: observation.clone(),
        value: Feedback {
            acquired_old,
            baseline,
            trials,
            repair,
            counterexample_certified,
            needs,
            next_policy,
            next_instrument,
            next_checkpoint,
        },
        reference: proposal.report_digest.clone(),
        uncertainty: error,
        provenance: observation.provenance.clone(),
        authority: "proposal".into(),
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

/// 公共执行入口：`recursion.specimen_round_feedback` 臂调用本名，算术仍在 `[observe]`。
pub fn evaluate_round_feedback(
    proposal: &SpecimenRound,
    observation: &RoundObservation,
) -> Result<RoundFeedback, String> {
    observe(proposal, observation)
}

pub(super) fn verify(report: &RoundFeedback) -> Result<(), String> {
    if observe(&report.proposal, &report.observation)? != *report {
        return Err("feedback differs from the committed proposal and paired observations".into());
    }
    Ok(())
}

/// Recompute the feedback from its own round and observation, and report every mismatch.
pub fn violations(report: &RoundFeedback) -> Vec<String> {
    verify(report).err().into_iter().collect()
}
