//! Only `Slot::open` can read a task reference here. Inventory uses public surfaces and
//! bindings only. An opening consumes choices bound to that very task, not a list of guesses
//! to test against truth. Lists of submissions are for *different historical policies*.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::surface::{Answer, BoundTrial, Question, Split};
use super::budget::{Event, Meter};
use super::judge::{validate_reference, Judge};
use super::policy::Selection;
use super::{hash, Version};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskCard {
    pub split: Split,
    pub cohort: String,
    pub case_id: String,
    pub instance_digest: String,
    pub question: Question,
    /// Binds the visible information including hypothesis order, NOT the truth.
    pub binding_digest: String,
}

pub(super) fn inventory(tasks: &[BoundTrial]) -> Result<Vec<TaskCard>, String> {
    let mut instances = BTreeMap::new();
    let mut cases = BTreeMap::new();
    let mut coordinates = BTreeSet::new();
    let mut cards = Vec::new();
    for b in tasks {
        let q = &b.trial.question;
        if [&b.case_id, &b.cohort, &b.instance_digest, &q.target]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err("empty case, cohort, instance_digest or target".into());
        }
        let partition = (b.split, &b.cohort, &b.case_id);
        if instances
            .insert(&b.instance_digest, partition)
            .is_some_and(|old| old != partition)
        {
            return Err(format!(
                "instance aliases or crosses a split: {}",
                b.instance_digest
            ));
        }
        if cases
            .insert(&b.case_id, &b.instance_digest)
            .is_some_and(|old| old != &b.instance_digest)
            || !coordinates.insert((&b.instance_digest, &q.target))
        {
            return Err(format!(
                "ambiguous case or duplicate trial: {} / {}",
                b.case_id, q.target
            ));
        }
        let mut theories = BTreeSet::new();
        for h in &q.hypotheses {
            if h.theory.trim().is_empty()
                || !theories.insert(&h.theory)
                || matches!(&h.prediction, Answer::Value(n) if !n.is_finite())
            {
                return Err(format!(
                    "empty/duplicate theory or nonfinite prediction: {} / {}",
                    b.case_id, q.target
                ));
            }
        }
        cards.push(TaskCard {
            split: b.split,
            cohort: b.cohort.clone(),
            case_id: b.case_id.clone(),
            instance_digest: b.instance_digest.clone(),
            question: q.clone(),
            binding_digest: hash(&(
                "bound-question/v1",
                b.split,
                &b.cohort,
                &b.case_id,
                &b.instance_digest,
                q,
            )),
        });
    }
    Ok(cards)
}

/// `bound` is private. Policy code gets only the fields allowed by its narrower interface.
pub(super) struct Slot<'a> {
    pub(super) index: usize,
    pub(super) card: &'a TaskCard,
    bound: &'a BoundTrial,
}

pub(super) fn partition<'a>(
    cards: &'a [TaskCard],
    tasks: &'a [BoundTrial],
) -> (Vec<Slot<'a>>, Vec<Slot<'a>>) {
    cards
        .iter()
        .zip(tasks)
        .enumerate()
        .map(|(index, (card, bound))| Slot { index, card, bound })
        .partition(|s| s.card.split == Split::Dev)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Submission {
    pub epoch: usize,
    pub instrument_digest: String,
    pub selection: Selection,
    /// Hash of public binding, policy version, epoch and single answer at commitment time.
    pub commitment: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct JudgedSubmission {
    pub submission: Submission,
    pub correct: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct Pending {
    task: usize,
    binding: String,
    submissions: Vec<Submission>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Opening {
    /// Index into ArenaReport.tasks. This is not a policy input.
    pub task: usize,
    pub truth: Answer,
    pub by_epoch: Vec<JudgedSubmission>,
}

impl Slot<'_> {
    pub(super) fn commit(&self, history: &[Version], meter: &mut Meter) -> Result<Pending, String> {
        let q = &self.card.question;
        let mut submissions = Vec::new();
        for (epoch, version) in history.iter().enumerate() {
            meter.charge(Event::TheoryPreview, q.hypotheses.len())?;
            meter.charge(Event::AnswerSelect, 1)?;
            let selection = version.policy.instrument.select(q);
            let id = &version.ids.instrument;
            let commitment = hash(&(
                "blind-selection/v1",
                &self.card.binding_digest,
                id,
                epoch,
                &selection,
            ));
            submissions.push(Submission {
                epoch,
                instrument_digest: id.clone(),
                selection,
                commitment,
            });
        }
        Ok(Pending {
            task: self.index,
            binding: self.card.binding_digest.clone(),
            submissions,
        })
    }

    pub(super) fn open(
        &self,
        pending: Pending,
        judge: &Judge,
        meter: &mut Meter,
    ) -> Result<Opening, String> {
        if pending.task != self.index
            || pending.binding != self.card.binding_digest
            || pending.submissions.is_empty()
        {
            return Err(
                "cannot open a task without submissions bound to its public surface".into(),
            );
        }
        meter.charge(Event::Reveal, 1)?;
        meter.charge(Event::JudgeAnswer, pending.submissions.len())?;
        let truth = &self.bound.trial.truth;
        validate_reference(truth)?;
        let by_epoch = pending
            .submissions
            .into_iter()
            .map(|submission| JudgedSubmission {
                correct: judge.correct(&submission.selection.answer, truth),
                submission,
            })
            .collect();
        Ok(Opening {
            task: self.index,
            truth: truth.clone(),
            by_epoch,
        })
    }
}
