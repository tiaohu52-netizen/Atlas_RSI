//! One unit per protocol event. No time, FLOP, byte, model-call or hardware equivalence is
//! implied. Materialized predictions are charged in full to EACH arm, including unused dev
//! windows and losing candidates. No claim is made about the cost of producing a prediction.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Counters of protocol events charged to one arm, one unit per event.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProtocolCost {
    /// Input has already materialized one question and one private reference per bound trial.
    /// Charging the reference slot neither inspects it nor grants an arm permission to open it.
    pub supplied_tasks: u64,
    /// Reference slots materialized, one per bound trial.
    pub supplied_references: u64,
    /// One prepaid slot for every supplied hypothesis, not just the winning theory.
    pub supplied_predictions: u64,
    /// Constructor previews one public target per offered challenge.
    pub challenge_previews: u64,
    /// Challenge choices made, one per development round.
    pub challenge_selections: u64,
    /// Number of hypotheses ranked by all instrument versions actually consulted.
    pub theory_previews: u64,
    /// One irrevocable answer (including abstention) per instrument consultation.
    pub answer_selections: u64,
    /// One opening per task per arm, shared across all the precommitted answers to it.
    pub truth_reveals: u64,
    /// Answer-level judgments charged to this arm.
    pub answer_judgments: u64,
    /// Individual alternative-theory judgments made only AFTER a selected dev truth is opened.
    pub dev_alternative_judgments: u64,
    /// Constructor update events charged.
    pub constructor_updates: u64,
    /// Number of theory vote records written; frozen arms incur no fictitious update costs.
    pub instrument_vote_updates: u64,
    /// Proposal-level comparisons charged, one per history-versus-final judgment.
    pub proposal_judgments: u64,
}

impl ProtocolCost {
    /// Sum of all counters; absent when the sum would overflow u64.
    pub fn total(&self) -> Option<u64> {
        [
            self.supplied_tasks,
            self.supplied_references,
            self.supplied_predictions,
            self.challenge_previews,
            self.challenge_selections,
            self.theory_previews,
            self.answer_selections,
            self.truth_reveals,
            self.answer_judgments,
            self.dev_alternative_judgments,
            self.constructor_updates,
            self.instrument_vote_updates,
            self.proposal_judgments,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Event {
    SupplyTask,
    SupplyReference,
    SupplyPrediction,
    ChallengePreview,
    ChallengeSelect,
    TheoryPreview,
    AnswerSelect,
    Reveal,
    JudgeAnswer,
    JudgeAlternative,
    UpdateConstructor,
    UpdateVote,
    JudgeProposal,
}

pub(super) struct Meter {
    pub(super) cost: ProtocolCost,
    cap: u64,
    remaining: u64,
}

impl Meter {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            cap,
            remaining: cap,
            cost: ProtocolCost::default(),
        }
    }

    pub(super) fn charge(&mut self, event: Event, n: usize) -> Result<(), String> {
        let n = u64::try_from(n).map_err(|_| "protocol event count overflow")?;
        self.remaining = self.remaining.checked_sub(n).ok_or_else(|| {
            format!(
                "per-arm protocol budget {} exceeded at {event:?}: {n} required, {} left",
                self.cap, self.remaining
            )
        })?;
        let counter = match event {
            Event::SupplyTask => &mut self.cost.supplied_tasks,
            Event::SupplyReference => &mut self.cost.supplied_references,
            Event::SupplyPrediction => &mut self.cost.supplied_predictions,
            Event::ChallengePreview => &mut self.cost.challenge_previews,
            Event::ChallengeSelect => &mut self.cost.challenge_selections,
            Event::TheoryPreview => &mut self.cost.theory_previews,
            Event::AnswerSelect => &mut self.cost.answer_selections,
            Event::Reveal => &mut self.cost.truth_reveals,
            Event::JudgeAnswer => &mut self.cost.answer_judgments,
            Event::JudgeAlternative => &mut self.cost.dev_alternative_judgments,
            Event::UpdateConstructor => &mut self.cost.constructor_updates,
            Event::UpdateVote => &mut self.cost.instrument_vote_updates,
            Event::JudgeProposal => &mut self.cost.proposal_judgments,
        };
        *counter += n; // Sum over all counters is bounded by the checked u64 cap.
        Ok(())
    }
}
