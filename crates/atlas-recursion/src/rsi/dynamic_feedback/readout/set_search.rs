//! Budgeted endpoint search for nonconvex accepted-set losses.
//!
//! The derivative of log odds is the difference of the conditional mean
//! velocity of rejected and accepted actions. The NLL derivative multiplies
//! this difference by the rejection probability, which is in [0, 1].

use super::{midpoint, EventSearch, Line, Trial};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::rc::Rc;

struct Slope {
    fall: f64,
    rise: f64,
}

impl Slope {
    fn from_groups(good: &[f64], bad: &[f64]) -> Self {
        if bad.is_empty() {
            return Self {
                fall: 0.0,
                rise: 0.0,
            };
        }
        let extrema = |row: &[f64]| {
            row.iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                    (lo.min(x), hi.max(x))
                })
        };
        let (good_min, good_max) = extrema(good);
        let (bad_min, bad_max) = extrema(bad);
        Self {
            fall: (good_max - bad_min).max(0.0),
            rise: (bad_max - good_min).max(0.0),
        }
    }

    fn lower(&self, left: f64, right: f64, width: f64) -> f64 {
        if self.fall == 0.0 {
            return left;
        }
        if self.rise == 0.0 {
            return right;
        }
        // Every point is reached from the left with slope at least -fall,
        // from the right with slope at most rise, and lies within half the
        // width of one of these points.
        let local = left.min(right) - self.fall.max(self.rise) * (width * 0.5);
        (left - self.fall * width)
            .max(right - self.rise * width)
            .max(local)
    }
}

struct Interval {
    left: Rc<Trial>,
    right: Rc<Trial>,
    lower: f64,
}

impl Ord for Interval {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lower
            .total_cmp(&self.lower)
            .then_with(|| other.left.step.total_cmp(&self.left.step))
            .then_with(|| other.right.step.total_cmp(&self.right.step))
    }
}

impl PartialOrd for Interval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Interval {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Interval {}

pub(super) fn minimize(
    line: &Line<'_>,
    zero: &Trial,
    endpoint: Trial,
    evaluations: &mut usize,
) -> Result<(Trial, EventSearch), String> {
    let error = line.request.caliber.loss_error_bound;
    let extent = endpoint.step;
    let actions = line.request.target.logits.len();
    let slopes: Vec<_> = line
        .velocity
        .elements()
        .chunks_exact(actions)
        .zip(&line.answers)
        .map(|(row, answer)| {
            let (good, bad) = answer.split(row);
            Slope::from_groups(&good, &bad)
        })
        .collect();
    let left = Rc::new(zero.clone());
    let right = Rc::new(endpoint);
    let mut best = if line.feasible(&right) && right.losses[0] < left.losses[0] {
        Rc::clone(&right)
    } else {
        Rc::clone(&left)
    };
    let enqueue = |pending: &mut BinaryHeap<Interval>, left: Rc<Trial>, right: Rc<Trial>| {
        let width = right.step - left.step;
        if width == 0.0 || line.drift_exceeds_tolerance(&left) {
            return;
        }
        let lower =
            |i: usize| (slopes[i].lower(left.losses[i], right.losses[i], width) - error).max(0.0);
        if line
            .request
            .anchors
            .iter()
            .zip(&line.references)
            .enumerate()
            .any(|(i, (anchor, reference))| lower(i + 1) - reference > anchor.loss_limit + error)
        {
            return;
        }
        pending.push(Interval {
            lower: lower(0),
            left,
            right,
        });
    };
    let mut pending = BinaryHeap::new();
    enqueue(&mut pending, left, right);
    let mut indivisible = Vec::new();
    let mut remaining = line.request.caliber.max_bisections;
    while let Some(interval) = pending.peek() {
        if remaining == 0 || best.losses[0] - interval.lower <= error {
            break;
        }
        let interval = pending.pop().expect("nonempty interval queue");
        let mid = midpoint(interval.left.step, interval.right.step);
        if mid == interval.left.step || mid == interval.right.step {
            indivisible.push(interval.lower);
            continue;
        }
        let trial = Rc::new(line.at(mid)?);
        *evaluations += 1;
        remaining -= 1;
        if line.feasible(&trial) && trial.losses[0] < best.losses[0] {
            best = Rc::clone(&trial);
        }
        enqueue(&mut pending, interval.left, Rc::clone(&trial));
        enqueue(&mut pending, trial, interval.right);
    }
    let unresolved: Vec<_> = pending
        .iter()
        .map(|interval| interval.lower)
        .chain(indivisible)
        .filter(|&lower| lower < best.losses[0])
        .collect();
    Ok((
        (*best).clone(),
        EventSearch {
            extent,
            target_nll_lower_bound: unresolved
                .iter()
                .copied()
                .fold((best.losses[0] - error).max(0.0), f64::min),
            pending_intervals: unresolved.len(),
        },
    ))
}
