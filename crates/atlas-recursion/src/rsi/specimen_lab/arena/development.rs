//! Prequential development. A window is spent once: first the constructor commits to one
//! challenge, then each historical instrument submits one answer, then the referee opens it.
//! Losing challenges are not opened, and their alternate theories never receive votes.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::budget::{Event, Meter};
use super::judge::Judge;
use super::policy::{Checkpoint, PolicyIds};
use super::trials::{Opening, Slot};
use super::{hash, ArenaConfig};

/// The four development arms; they differ only in which policy components update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    /// Epoch 0 checkpoint only: no policy component updates.
    Frozen,
    /// Only the constructor policy updates.
    ConstructorOnly,
    /// Only the instrument policy updates.
    InstrumentOnly,
    /// Both policies update.
    Both,
}

pub(super) const ARMS: [Arm; 4] = [
    Arm::Frozen,
    Arm::ConstructorOnly,
    Arm::InstrumentOnly,
    Arm::Both,
];

/// One content-addressed policy checkpoint with its identity strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Version {
    /// Content digests of the constructor and instrument components.
    pub ids: PolicyIds,
    /// The checkpoint those identities address.
    pub policy: Checkpoint,
}

impl Version {
    fn new(policy: Checkpoint) -> Self {
        Self {
            ids: policy.ids(),
            policy,
        }
    }
}

/// One spent development window: commitment, opening and feedback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DevRound {
    /// Round number starting at 1; epoch 0 is the shared frozen opponent.
    pub epoch: usize,
    /// Policy identities that selected the challenge and answered it before the opening.
    pub parent: PolicyIds,
    /// Task indices into the shared public inventory. The selected task is `opening.task`.
    pub offered: Vec<usize>,
    /// Binds the ordered public menu, prior constructor, reason and picked task before opening.
    pub challenge_commitment: String,
    /// Receipt of the prior counterexample this round's constructor matched; absent when the first candidate was taken.
    pub constructor_matched_dev_receipt: Option<String>,
    /// The opened task with one judged answer per epoch.
    pub opening: Opening,
    /// Dev feedback only; the selected answer is judged separately in `opening`.
    pub theory_hits: BTreeMap<String, bool>,
    /// Whether the selected answer missed while at least one offered theory hit.
    pub solvable_counterexample: bool,
    /// Digest of the feedback this round produced.
    pub dev_receipt: String,
    /// Policy identities after the updates this arm allowed.
    pub child: PolicyIds,
}

pub(super) struct Trained {
    pub(super) arm: Arm,
    pub(super) history: Vec<Version>,
    pub(super) dev: Vec<DevRound>,
    pub(super) meter: Meter,
}

pub(super) fn train(
    arm: Arm,
    config: &ArenaConfig,
    slots: &[Slot<'_>],
    judge: &Judge,
    mut meter: Meter,
) -> Result<Trained, String> {
    let mut history = vec![Version::new(Checkpoint::default())];
    let mut dev = Vec::new();
    for (round, window) in slots
        .chunks_exact(config.candidates_per_round)
        .take(config.rounds)
        .enumerate()
    {
        let parent = &history[round];
        meter.charge(Event::ChallengePreview, window.len())?;
        let targets: Vec<_> = window
            .iter()
            .map(|s| s.card.question.target.as_str())
            .collect();
        meter.charge(Event::ChallengeSelect, 1)?;
        let (chosen, matched) = parent.policy.constructor.choose(&targets);
        let slot = &window[chosen];
        let challenge_commitment = hash(&(
            "blind-challenge/v1",
            round + 1,
            &parent.ids.constructor,
            window
                .iter()
                .map(|s| &s.card.binding_digest)
                .collect::<Vec<_>>(),
            chosen,
            &matched,
        ));
        let question = &slot.card.question;
        let pending = slot.commit(&history, &mut meter)?;
        let opening = slot.open(pending, judge, &mut meter)?;

        meter.charge(Event::JudgeAlternative, question.hypotheses.len())?;
        let theory_hits: BTreeMap<_, _> = question
            .hypotheses
            .iter()
            .map(|h| {
                (
                    h.theory.clone(),
                    judge.correct(&h.prediction, &opening.truth),
                )
            })
            .collect();
        let counterexample =
            !opening.by_epoch[round].correct && theory_hits.values().any(|&hit| hit);
        // Do not hash absolute inventory offsets: moving held-out rows must not teach a policy.
        let dev_receipt = hash(&(
            "dev-feedback/v1",
            round + 1,
            judge.tolerance,
            &parent.ids,
            &challenge_commitment,
            &slot.card.binding_digest,
            &opening.by_epoch,
            &opening.truth,
            &theory_hits,
        ));
        let mut child = parent.policy.clone();
        if matches!(arm, Arm::ConstructorOnly | Arm::Both) {
            meter.charge(Event::UpdateConstructor, 1)?;
            child
                .constructor
                .update(&question.target, counterexample, &dev_receipt);
        }
        if matches!(arm, Arm::InstrumentOnly | Arm::Both) {
            meter.charge(Event::UpdateVote, theory_hits.len())?;
            child
                .instrument
                .update(&question.target, &theory_hits, &dev_receipt);
        }
        let child = Version::new(child);
        dev.push(DevRound {
            epoch: round + 1,
            parent: parent.ids.clone(),
            offered: window.iter().map(|s| s.index).collect(),
            challenge_commitment,
            constructor_matched_dev_receipt: matched,
            opening,
            theory_hits,
            solvable_counterexample: counterexample,
            dev_receipt,
            child: child.ids.clone(),
        });
        history.push(child);
    }
    Ok(Trained {
        arm,
        history,
        dev,
        meter,
    })
}
