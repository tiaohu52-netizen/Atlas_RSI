//! Both policies are content-addressed values. Neither policy takes a bound trial, a judge,
//! split/cohort/case metadata, or a reference answer as a selection argument.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::surface::{Answer, Question};
use super::hash;

/// Full-information development evidence for one (target, theory) pair. No answers are cached.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TheoryRecord {
    /// Development hits accumulated for this theory on its target.
    pub hits: u64,
    /// Development misses accumulated for this theory on its target.
    pub misses: u64,
    /// Last receipt incorporated. Earlier receipts remain in the arm's ordered development log.
    pub last_dev_receipt: String,
}

/// Accumulated signed votes: one vote for a hit, minus one for a miss. An unseen theory has
/// a neutral prior (not a measured zero accuracy). Equal votes preserve the question's
/// declared hypothesis order. Names are opaque evidence keys, never interpreted as answers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InstrumentPolicy {
    /// Target to theory to vote record; unseen pairs carry the neutral prior.
    pub by_target: BTreeMap<String, BTreeMap<String, TheoryRecord>>,
}

/// One instrument decision for a question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Selection {
    /// None means there was no hypothesis; a selected theory may itself explicitly abstain.
    pub theory: Option<String>,
    /// Answer sent to judgment; abstention when no theory was selected.
    pub answer: Answer,
    /// Development receipt of the covering counterexample, when the selected record has one.
    pub matched_dev_receipt: Option<String>,
}

impl InstrumentPolicy {
    pub(super) fn select(&self, question: &Question) -> Selection {
        let history = self.by_target.get(&question.target);
        let mut best = None;
        for h in &question.hypotheses {
            let record = history.and_then(|theories| theories.get(&h.theory));
            let votes = record.map_or(0, |r| i128::from(r.hits) - i128::from(r.misses));
            if best
                .as_ref()
                .map_or(true, |(incumbent, _, _)| votes > *incumbent)
            {
                best = Some((votes, h, record));
            }
        }
        match best {
            Some((_, h, record)) => Selection {
                theory: Some(h.theory.clone()),
                answer: h.prediction.clone(),
                matched_dev_receipt: record.map(|r| r.last_dev_receipt.clone()),
            },
            None => Selection {
                theory: None,
                answer: Answer::Abstain,
                matched_dev_receipt: None,
            },
        }
    }

    pub(super) fn update(
        &mut self,
        target: &str,
        outcomes: &BTreeMap<String, bool>,
        receipt: &str,
    ) {
        for (theory, &hit) in outcomes {
            let r = self
                .by_target
                .entry(target.into())
                .or_default()
                .entry(theory.clone())
                .or_default();
            if hit {
                r.hits += 1;
            } else {
                r.misses += 1;
            }
            r.last_dev_receipt = receipt.into();
        }
    }
}

/// A one-round memory: try a fresh challenge with the target of the last *solvable* dev miss.
/// Otherwise use the first candidate in the preregistered window. No oracle pre-scoring.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ConstructorPolicy {
    /// Retained solvable miss; absence means the first candidate is taken.
    pub counterexample: Option<Counterexample>,
}

/// The last solvable development miss the constructor remembers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Counterexample {
    /// Target of the missed challenge.
    pub target: String,
    /// Development receipt that recorded the miss.
    pub dev_receipt: String,
}

impl ConstructorPolicy {
    pub(super) fn choose(&self, targets: &[&str]) -> (usize, Option<String>) {
        let matched = self.counterexample.as_ref().and_then(|prior| {
            targets
                .iter()
                .position(|&target| target == prior.target)
                .map(|i| (i, prior))
        });
        matched.map_or((0, None), |(i, prior)| (i, Some(prior.dev_receipt.clone())))
    }

    pub(super) fn update(&mut self, target: &str, counterexample: bool, receipt: &str) {
        self.counterexample = counterexample.then(|| Counterexample {
            target: target.into(),
            dev_receipt: receipt.into(),
        });
    }
}

/// Content-addressed identities of one policy checkpoint's components.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyIds {
    /// Digest of the constructor policy.
    pub constructor: String,
    /// Digest of the instrument policy.
    pub instrument: String,
}

/// Epoch zero is the common frozen opponent. One checkpoint per round is retained even if
/// it was worse or unchanged; final evaluation never picks the best epoch after the fact.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Checkpoint {
    /// Constructor component state.
    pub constructor: ConstructorPolicy,
    /// Instrument component state.
    pub instrument: InstrumentPolicy,
}

impl Checkpoint {
    pub(super) fn ids(&self) -> PolicyIds {
        PolicyIds {
            constructor: hash(&("target-counterexample/v1", &self.constructor)),
            instrument: hash(&("target-theory-votes/v1", &self.instrument)),
        }
    }
}
