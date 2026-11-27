//! Compare independently observed children on the same committed development case.

use super::{best_strategy, digest, Policy, SpecimenRound, Stage};
use atlas_formula::{library, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_ROUND_OBSERVATION: &str = "atlas.specimen_round_observation/1";
pub const SCHEMA_ROUND_FEEDBACK: &str = "atlas.specimen_round_feedback/1";

/// Log masses of the independently defined accepted sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LogMass {
    pub old: f64,
    pub new: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Branch {
    pub probe: Option<String>,
    pub checkpoint: String,
    pub log_mass: LogMass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoundObservation {
    pub schema: String,
    pub proposal: String,
    pub parent_checkpoint: String,
    pub challenge: String,
    pub parent_log_mass: LogMass,
    pub baseline: Option<Branch>,
    pub trials: BTreeMap<String, Branch>,
    pub repair: Option<Branch>,
    /// Reference to the measurements, separate from the forecast receipt.
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    pub old_loss_nats: f64,
    pub new_gain_nats: f64,
    /// Absent when the parent does not resolve acquisition of the old task.
    pub utility: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Need {
    Baseline,
    StrategyProbe { strategy: String },
    Trial { strategy: String },
    Repair { probe: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Feedback {
    pub acquired_old: bool,
    pub baseline: Option<Comparison>,
    pub trials: BTreeMap<String, Comparison>,
    pub repair: Option<Comparison>,
    pub counterexample_certified: bool,
    pub needs: Vec<Need>,
    pub next_policy: Option<Policy>,
    pub next_instrument: Option<String>,
    pub next_checkpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoundFeedback {
    pub schema: String,
    pub proposal: SpecimenRound,
    pub observation: RoundObservation,
    pub value: Feedback,
    pub reference: String,
    /// Absolute error bound for a difference of two measured log masses.
    pub uncertainty: f64,
    pub provenance: String,
    pub authority: String,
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
    match library().eval(name, &operands) {
        Some(Ok(Value::Scalar(utility))) if utility.is_finite() => Ok(utility),
        _ => Err("retention utility is not a finite scalar".into()),
    }
}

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

pub(super) fn verify(report: &RoundFeedback) -> Result<(), String> {
    if observe(&report.proposal, &report.observation)? != *report {
        return Err("feedback differs from the committed proposal and paired observations".into());
    }
    Ok(())
}

pub fn violations(report: &RoundFeedback) -> Vec<String> {
    verify(report).err().into_iter().collect()
}
