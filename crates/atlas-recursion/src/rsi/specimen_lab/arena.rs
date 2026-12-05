//! Replayable two-player experience, not SFT. All arms start from identical policies, see the
//! same ordered dev menus, and have the same protocol-unit cap. Actual costs, including losing
//! and prepaid candidates, are reported, not padded. Upstream simulation, hashing, allocation,
//! wall time and FLOPs are not measured. The public prior is question order, not family lore.
//!
//! Regression and sealed references are opened only after ALL arms and historical submissions
//! are frozen. Calibration has its own planted references, never final-set feedback. The unit
//! of inference is a paired task on this supplied panel, not an independent model population.

mod budget;
mod calibration;
mod development;
mod evaluation;
mod judge;
mod policy;
mod trials;

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::surface::{BoundTrial, Split};
use crate::contract::{canonical, sha256_text};
use budget::{Event, Meter};
use development::{train, ARMS};
use evaluation::{compare, FrozenPanel};
use judge::Judge;

pub use budget::ProtocolCost;
pub use calibration::{CalibrationAudit, ControlPair, JudgeControl};
pub use development::{Arm, DevRound, Version};
pub use evaluation::{ArmReport, Comparison, HistoryComparison};
pub use judge::{OldCapability, PairedScore};
pub use policy::{
    Checkpoint, ConstructorPolicy, Counterexample, InstrumentPolicy, PolicyIds, Selection,
    TheoryRecord,
};
pub use trials::{JudgedSubmission, Opening, Submission, TaskCard};

/// Dev order is the relative order in the supplied task slice after filtering by split.
/// Exactly `rounds * candidates_per_round` distinct dev offers are scheduled, one chosen
/// per window. Extra inputs are charged for materialization but cannot supply feedback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArenaConfig {
    /// Number of development rounds; each round opens one window of candidates.
    pub rounds: usize,
    /// Distinct dev offers per round; exactly one is selected from each window.
    pub candidates_per_round: usize,
    /// Protocol-unit cap applied identically to every arm; overspend is reported, never padded.
    pub max_protocol_units_per_arm: u64,
    /// One caller-declared absolute tolerance in the question's units, including calibration.
    pub absolute_tolerance: f64,
    /// Caller-declared positive normal quantile for Foundry's Wilson intervals.
    pub calibration_z: f64,
}

impl ArenaConfig {
    fn required_dev(&self) -> Result<usize, String> {
        if self.rounds == 0 || self.candidates_per_round == 0 {
            return Err("rounds and candidates_per_round must be positive".into());
        }
        if !self.absolute_tolerance.is_finite() || self.absolute_tolerance < 0.0 {
            return Err("absolute_tolerance must be finite and nonnegative".into());
        }
        if self.calibration_z <= 0.0 || !(self.calibration_z * self.calibration_z).is_finite() {
            return Err("calibration_z must be positive with a finite square".into());
        }
        self.rounds
            .checked_mul(self.candidates_per_round)
            .ok_or_else(|| "development window count overflow".into())
    }
}

/// Pairwise final-panel contrast between two arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmContrast {
    /// Earlier arm in the arm order, used as the comparison's reference side.
    pub reference_arm: Arm,
    /// Later arm, used as the comparison's candidate side.
    pub candidate_arm: Arm,
    /// Paired comparison over identical final rows.
    pub comparison: Comparison,
}

/// Evidence of one replayable arena run over the supplied panel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArenaReport {
    /// Protocol identifier of this arena run.
    pub protocol: String,
    /// The reported counts are logical protocol events, not model FLOPs or timings.
    pub cost_basis: String,
    /// Configuration the run was executed with.
    pub config: ArenaConfig,
    /// Task-card inventory derived from the supplied trials.
    pub tasks: Vec<TaskCard>,
    /// A nonempty overlap precludes an unseen-cohort claim. Even disjoint labels are declarations,
    /// not proof that two mechanisms or physical models are independent.
    pub dev_sealed_cohort_overlap: Vec<String>,
    /// Judge calibration audit, including its planted controls.
    pub calibration: CalibrationAudit,
    /// One arm report per arm, in arm order.
    pub arms: Vec<ArmReport>,
    /// Binds every arm's final panel submission before any final opening. Not a timestamp.
    pub tournament_commitment: String,
    /// Pairwise last-vs-last contrasts on identical rows (including negative and null results).
    pub contrasts: Vec<ArmContrast>,
    /// Post-tournament comparisons are shared analysis, not hidden work by the winning arm.
    pub shared_contrast_judgments: usize,
}

fn hash<T: Serialize>(v: &T) -> String {
    sha256_text(&canonical(v))
}

/// Evaluate and return evidence only. No deployment, model weight updates or external I/O.
pub fn run_arena(config: &ArenaConfig, tasks: &[BoundTrial]) -> Result<ArenaReport, String> {
    run_with_judge(config, tasks, &Judge::protocol(config.absolute_tolerance))
}

fn run_with_judge(
    config: &ArenaConfig,
    tasks: &[BoundTrial],
    judge: &Judge,
) -> Result<ArenaReport, String> {
    let required_dev = config.required_dev()?;
    let mut meters = Vec::new();
    // Charge all inputs before consuming their surfaces; shape counts do not open references.
    for arm in ARMS {
        let mut meter = Meter::new(config.max_protocol_units_per_arm);
        meter.charge(Event::SupplyTask, tasks.len())?;
        meter.charge(Event::SupplyReference, tasks.len())?;
        for b in tasks {
            meter.charge(Event::SupplyPrediction, b.trial.question.hypotheses.len())?;
        }
        meters.push((arm, meter));
    }
    let cards = trials::inventory(tasks)?;
    let (dev, final_panel) = trials::partition(&cards, tasks);
    if dev.len() < required_dev {
        return Err(format!(
            "{required_dev} distinct dev offers required, only {} supplied",
            dev.len()
        ));
    }
    if !final_panel.iter().any(|s| s.card.split == Split::Sealed) {
        return Err("no sealed tasks for the blind final panel".into());
    }
    let dev_cohorts: BTreeSet<_> = dev.iter().map(|s| &s.card.cohort).collect();
    let sealed_cohorts: BTreeSet<_> = final_panel
        .iter()
        .filter(|s| s.card.split == Split::Sealed)
        .map(|s| &s.card.cohort)
        .collect();
    let overlap = dev_cohorts
        .intersection(&sealed_cohorts)
        .map(|s| (*s).clone())
        .collect();
    let calibration = calibration::calibrate(judge, config.calibration_z)?;
    let trained = meters
        .into_iter()
        .map(|(arm, meter)| train(arm, config, &dev, judge, meter))
        .collect::<Result<Vec<_>, _>>()?;
    let panels = trained
        .into_iter()
        .map(|arm| FrozenPanel::freeze(arm, &final_panel))
        .collect::<Result<Vec<_>, _>>()?;
    let tournament_commitment = hash(&(
        "four-frozen-panels/v1",
        panels
            .iter()
            .map(|p| &p.commitment_digest)
            .collect::<Vec<_>>(),
    ));
    let arms = panels
        .into_iter()
        .map(|p| p.reveal(&final_panel, &cards, judge, calibration.passed_controls))
        .collect::<Result<Vec<_>, _>>()?;

    let mut contrasts = Vec::new();
    for (i, before) in arms.iter().enumerate() {
        for after in &arms[i + 1..] {
            let comparison = compare(
                (&before.final_openings, config.rounds),
                (&after.final_openings, config.rounds),
                &cards,
                judge,
                calibration.passed_controls,
            )?;
            contrasts.push(ArmContrast {
                reference_arm: before.arm,
                candidate_arm: after.arm,
                comparison,
            });
        }
    }
    Ok(ArenaReport {
        protocol: "specimen-lab/paired-experience/1".into(),
        cost_basis: "One unit per protocol event, including supplied tasks, references and predictions; same per-arm cap, actual spend. Shared calibration and cross-arm judgments are separate. Not FLOPs, backend calls or wall time.".into(),
        config: config.clone(),
        tasks: cards,
        dev_sealed_cohort_overlap: overlap,
        calibration,
        arms,
        tournament_commitment,
        shared_contrast_judgments: contrasts.len(),
        contrasts,
    })
}

#[cfg(test)]
mod tests;
