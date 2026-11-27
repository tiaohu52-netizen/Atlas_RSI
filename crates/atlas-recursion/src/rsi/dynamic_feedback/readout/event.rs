//! Accepted action events on a single categorical readout.

use super::{eval, matrix, nll};
use atlas_formula::Value;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// An accepted action or a nonempty set of accepted actions, by index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Answer {
    /// The original integer representation for a one-action event.
    Single(usize),
    /// An event with explicitly enumerated accepted actions.
    Set(Vec<usize>),
}

impl Answer {
    fn indices(&self) -> &[usize] {
        match self {
            Self::Single(index) => std::slice::from_ref(index),
            Self::Set(indices) => indices,
        }
    }

    pub(super) fn single(&self) -> Option<usize> {
        match self.indices() {
            [index] => Some(*index),
            _ => None,
        }
    }

    pub(super) fn valid(&self, actions: usize) -> bool {
        let mut seen = BTreeSet::new();
        !self.indices().is_empty()
            && self
                .indices()
                .iter()
                .all(|&i| i < actions && seen.insert(i))
    }

    fn membership(&self, actions: usize) -> Vec<bool> {
        let mut accepted = vec![false; actions];
        for &index in self.indices() {
            accepted[index] = true;
        }
        accepted
    }

    pub(super) fn split<'a>(&self, values: &'a [f64]) -> (Vec<f64>, Vec<f64>) {
        let (inside, outside): (Vec<_>, Vec<_>) = values
            .iter()
            .copied()
            .zip(self.membership(values.len()))
            .partition(|(_, accepted)| *accepted);
        let untag = |values: Vec<(f64, bool)>| values.into_iter().map(|(x, _)| x).collect();
        (untag(inside), untag(outside))
    }
}

/// Embed the distribution conditional on acceptance in the original action order.
pub(super) fn conditional(logits: &[f64], answer: &Answer) -> Result<Value, String> {
    if let Some(index) = answer.single() {
        let mut q = vec![0.0; logits.len()];
        q[index] = 1.0;
        return Ok(Value::Vector(q));
    }
    let accepted = answer.membership(logits.len());
    let selected = Value::Vector(
        logits
            .iter()
            .zip(&accepted)
            .filter_map(|(&z, &accept)| accept.then_some(z))
            .collect(),
    );
    let probabilities = eval("readout_event_conditional", &[selected])?;
    let mut p = probabilities.elements().iter().copied();
    Ok(Value::Vector(
        accepted
            .into_iter()
            .map(|accept| {
                if accept {
                    p.next().expect("conditional action axis")
                } else {
                    0.0
                }
            })
            .collect(),
    ))
}

pub(in super::super) fn probe_nll(logits: &[f64], answer: &Answer) -> Result<f64, String> {
    if let Some(index) = answer.single() {
        return nll(matrix([logits], logits.len()), &[index]).map(|losses| losses[0]);
    }
    let (mut good, mut bad) = answer.split(logits);
    if bad.is_empty() {
        // A finite categorical distribution assigns mass one to its support.
        return Ok(0.0);
    }
    let center = |group: &mut [f64]| {
        let peak = group.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        group.iter_mut().for_each(|logit| *logit -= peak);
        peak
    };
    let gap = center(&mut bad) - center(&mut good);
    let loss = eval(
        "readout_event_nll",
        &[Value::Vector(good), Value::Vector(bad), Value::Scalar(gap)],
    )?;
    Ok(loss.elements()[0])
}

pub(super) fn batch_nll(
    logits: &Value,
    actions: usize,
    answers: &[&Answer],
) -> Result<Vec<f64>, String> {
    if let Some(indices) = answers
        .iter()
        .map(|a| a.single())
        .collect::<Option<Vec<_>>>()
    {
        return nll(logits.clone(), &indices);
    }
    logits
        .elements()
        .chunks_exact(actions)
        .zip(answers)
        .map(|(row, answer)| probe_nll(row, answer))
        .collect()
}
