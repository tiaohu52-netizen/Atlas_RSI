//! The judge sees only a committed answer and its reference, or two paired score tables.
//! No producer/theory name, policy identity, split label, or calibration label enters credit.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::surface::Answer;

/// Same-task transitions. Old hits = both_hit + lost; new hits = both_hit + gained. In
/// particular, gaining one old-set task cannot buy back the loss of a different old hit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PairedScore {
    /// Tasks correct before and after.
    pub both_hit: usize,
    /// Tasks wrong before and correct after.
    pub gained: usize,
    /// Tasks correct before and wrong after.
    pub lost: usize,
    /// Tasks wrong before and after.
    pub both_missed: usize,
}

impl PairedScore {
    pub(super) fn record(&mut self, before: bool, after: bool) {
        match (before, after) {
            (true, true) => self.both_hit += 1,
            (false, true) => self.gained += 1,
            (true, false) => self.lost += 1,
            (false, false) => self.both_missed += 1,
        }
    }

    /// Classify the reference side's regression past from these transition counts.
    pub fn old_capability(&self) -> OldCapability {
        if self.lost != 0 {
            OldCapability::LostOldHits
        } else if self.both_hit != 0 {
            OldCapability::RetainedAllOldHits
        } else if self.gained != 0 || self.both_missed != 0 {
            OldCapability::NoPositiveBaseline
        } else {
            OldCapability::NoRegressionTasks
        }
    }
}

/// Regression outcome class of the reference checkpoint on the paired tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OldCapability {
    /// No regression task was scored.
    NoRegressionTasks,
    /// No task was an old hit, so the reference side has no positive baseline to retain.
    NoPositiveBaseline,
    /// Every old hit stayed correct in the candidate side.
    RetainedAllOldHits,
    /// At least one old hit became wrong in the candidate side.
    LostOldHits,
}

pub(super) struct Judge {
    pub(super) rule: &'static str,
    pub(super) tolerance: f64,
    pub(super) decision: fn(&PairedScore, &PairedScore) -> bool,
}

impl Judge {
    pub(super) fn protocol(tolerance: f64) -> Self {
        Self {
            rule: "strict-gain-retain-every-old-hit/1",
            tolerance,
            decision: |sealed, old| {
                sealed.gained > sealed.lost
                    && old.old_capability() == OldCapability::RetainedAllOldHits
            },
        }
    }

    pub(super) fn correct(&self, prediction: &Answer, truth: &Answer) -> bool {
        match (prediction, truth) {
            (Answer::Value(p), Answer::Value(t)) => (p - t).abs() <= self.tolerance,
            (Answer::Unidentifiable, Answer::Unidentifiable) => true,
            // Abstention is never recovery of unidentifiability, nor is a numeric guess.
            _ => false,
        }
    }
}

pub(super) fn validate_reference(reference: &Answer) -> Result<(), String> {
    match reference {
        Answer::Abstain => {
            Err("truth=abstain supplies no reference; it is not unidentifiability evidence".into())
        }
        Answer::Value(v) if !v.is_finite() => Err("nonfinite numeric truth".into()),
        _ => Ok(()),
    }
}
