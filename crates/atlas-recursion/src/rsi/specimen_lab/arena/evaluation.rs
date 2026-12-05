//! Freeze the entire tournament before opening even the first final reference. Historical
//! checkpoints are fixed opponents, not extra attempts available to the last checkpoint.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::surface::Split;
use super::budget::{Event, ProtocolCost};
use super::development::{Arm, DevRound, Trained, Version};
use super::hash;
use super::judge::{Judge, OldCapability, PairedScore};
use super::trials::{Opening, Pending, Slot, TaskCard};

/// Frozen final-panel comparison of one checkpoint against another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    /// Paired score over sealed tasks.
    pub sealed: PairedScore,
    /// Sealed paired scores grouped by question target.
    pub sealed_by_target: BTreeMap<String, PairedScore>,
    /// Post-reveal breakdown only; no cohort reaches either policy.
    pub sealed_by_cohort: BTreeMap<String, PairedScore>,
    /// Paired score over regression tasks.
    pub regression: PairedScore,
    /// Regression capability class of the reference checkpoint.
    pub old_capability: OldCapability,
    /// Output of the tested judge, not the label of a calibration fixture.
    pub judge_accepts: bool,
    /// A proposal has evidence on this finite panel only, and only with a non-vacuous
    /// regression and passing independent controls. Never an instruction to promote a policy.
    pub supports_proposal: bool,
}

/// One earlier checkpoint compared with the preregistered final checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HistoryComparison {
    /// Epoch of the earlier checkpoint.
    pub old_epoch: usize,
    /// Epoch of the preregistered final checkpoint.
    pub final_epoch: usize,
    /// The paired comparison between those two epochs.
    pub comparison: Comparison,
}

/// Complete evidence of one arm: development history, frozen panel, contrasts and cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmReport {
    /// Which policy components this arm updates.
    pub arm: Arm,
    /// One checkpoint per epoch, starting at the shared frozen epoch 0.
    pub history: Vec<Version>,
    /// Development rounds in order, one per spent window.
    pub dev: Vec<DevRound>,
    /// Digest binding the committed final panel before any reveal.
    pub final_commitment_digest: String,
    /// Same ordered final panel in each arm, with a separate credit decision for each epoch.
    pub final_openings: Vec<Opening>,
    /// Each earlier checkpoint compared to the preregistered last checkpoint, not a maximum.
    pub versus_history: Vec<HistoryComparison>,
    /// Protocol events charged to this arm.
    pub costs: ProtocolCost,
    /// Sum of all charged counters; bounded by the per-arm cap.
    pub total_protocol_units: u64,
}

pub(super) struct FrozenPanel {
    trained: Trained,
    pending: Vec<Pending>,
    pub(super) commitment_digest: String,
}

impl FrozenPanel {
    pub(super) fn freeze(mut trained: Trained, final_panel: &[Slot<'_>]) -> Result<Self, String> {
        let pending = final_panel
            .iter()
            .map(|s| s.commit(&trained.history, &mut trained.meter))
            .collect::<Result<Vec<_>, _>>()?;
        let commitment_digest = hash(&("frozen-panel/v1", trained.arm, &pending));
        Ok(Self {
            trained,
            pending,
            commitment_digest,
        })
    }

    pub(super) fn reveal(
        self,
        final_panel: &[Slot<'_>],
        cards: &[TaskCard],
        judge: &Judge,
        calibrated: bool,
    ) -> Result<ArmReport, String> {
        let Trained {
            arm,
            history,
            dev,
            mut meter,
        } = self.trained;
        let final_openings = final_panel
            .iter()
            .zip(self.pending)
            .map(|(s, pending)| s.open(pending, judge, &mut meter))
            .collect::<Result<Vec<_>, _>>()?;
        let final_epoch = history.len() - 1;
        let mut versus_history = Vec::new();
        for old_epoch in 0..final_epoch {
            meter.charge(Event::JudgeProposal, 1)?;
            let comparison = compare(
                (&final_openings, old_epoch),
                (&final_openings, final_epoch),
                cards,
                judge,
                calibrated,
            )?;
            versus_history.push(HistoryComparison {
                old_epoch,
                final_epoch,
                comparison,
            });
        }
        let total_protocol_units = meter.cost.total().ok_or("protocol cost overflow")?;
        Ok(ArmReport {
            arm,
            history,
            dev,
            final_commitment_digest: self.commitment_digest,
            final_openings,
            versus_history,
            costs: meter.cost,
            total_protocol_units,
        })
    }
}

pub(super) fn compare(
    before: (&[Opening], usize),
    after: (&[Opening], usize),
    cards: &[TaskCard],
    judge: &Judge,
    calibrated: bool,
) -> Result<Comparison, String> {
    let (mut sealed, mut regression) = (PairedScore::default(), PairedScore::default());
    let mut sealed_by_target = BTreeMap::<String, PairedScore>::new();
    let mut sealed_by_cohort = BTreeMap::<String, PairedScore>::new();
    if before.0.len() != after.0.len() {
        return Err("different final panel lengths".into());
    }
    for (a, b) in before.0.iter().zip(after.0) {
        if a.task != b.task || a.truth != b.truth {
            return Err("unpaired final task or truth".into());
        }
        let (old, new) = (a.by_epoch[before.1].correct, b.by_epoch[after.1].correct);
        let card = &cards[a.task];
        match card.split {
            Split::Dev => return Err("development task in final comparison".into()),
            Split::Regression => regression.record(old, new),
            Split::Sealed => {
                sealed.record(old, new);
                sealed_by_cohort
                    .entry(card.cohort.clone())
                    .or_default()
                    .record(old, new);
                sealed_by_target
                    .entry(card.question.target.clone())
                    .or_default()
                    .record(old, new);
            }
        }
    }
    let judge_accepts = (judge.decision)(&sealed, &regression);
    Ok(Comparison {
        old_capability: regression.old_capability(),
        sealed,
        sealed_by_target,
        sealed_by_cohort,
        regression,
        judge_accepts,
        supports_proposal: calibrated && judge_accepts,
    })
}
