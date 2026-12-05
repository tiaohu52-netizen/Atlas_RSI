//! Frozen measurement of an externally fitted, two-gain last-write memory, not a Transformer.
//! Receipts are checked against immutable checkpoints. No optimizer, fitting, file access,
//! or executor invocation is available here. Scores are binary64; zero is a tie (task miss).

use super::surface::{Answer, Hypothesis, Question, Trial};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub mod feedback;

/// Ordered writes, followed by a query and a separate terminal cue. Values/cues are ±1.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    /// Addresses written in presentation order; a later write to the same address supersedes the earlier one during replay.
    pub keys: Vec<u32>,
    /// Stored value per write, one entry for each `keys` element; every value is -1 or +1.
    pub values: Vec<i8>,
    /// Address probed after the writes; it must occur in `keys`, and the last write to it supplies the read value.
    pub query: u32,
    /// Terminal cue read beside the key/value memory; -1 or +1, multiplied by `RetrievalCase::hint_scale`.
    pub hint: i8,
}

impl Prompt {
    /// Independent task interpreter. A later write to the same address replaces the first.
    fn task_value(&self) -> Result<i8, String> {
        if self.keys.len() != self.values.len()
            || !matches!(self.hint, -1 | 1)
            || self.values.iter().any(|&v| !matches!(v, -1 | 1))
        {
            return Err("retrieval needs paired key/value writes and binary values/cue".into());
        }
        let mut registers = BTreeMap::new();
        for (&key, &value) in self.keys.iter().zip(&self.values) {
            registers.insert(key, value);
        }
        registers
            .get(&self.query)
            .copied()
            .ok_or_else(|| "retrieval query has no matching key".into())
    }
}

/// A frozen memory state with content-addressed identity, ancestry and observed-example count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    /// [gain on matching value, gain on scaled terminal cue].
    pub weights: [f64; 2],
    /// Content digest over the hint scale and both gains; every receipt audit recomputes it and must reproduce this string.
    pub state_id: String,
    /// Identity of the state this checkpoint was updated from; absent only for the initial checkpoint, which has no predecessor.
    pub parent_state_id: Option<String>,
    /// Presentations in this checkpoint's own batch; excludes its ancestry and dev probes.
    pub examples_seen: usize,
}

/// Declared optimizer evidence for the three checkpoints of one case; audited against the frozen kernel, never produced here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingReceipt {
    /// Free-form identifier of the run that produced the checkpoints; must be non-empty.
    pub provenance: String,
    /// Generator provenance only; never used to regenerate labels, predictions or weights.
    pub seed: u64,
    /// Optimizer recipe identifier; the audit accepts only `one-mean-gradient-step/half-squared-error-v1`.
    pub optimizer: String,
    /// Learning rate of the warmup step that turns `initial` into `parent`.
    pub parent_rate: f64,
    /// Learning rate of the single update step that turns `parent` into each child checkpoint.
    pub update_rate: f64,
    /// Common number of training examples per sibling. Not a total-cost equivalence.
    pub batch_examples: usize,
    /// Prompts presented by the warmup step; their writes define the parent batch.
    pub warmup: Vec<Prompt>,
    /// Prompts scored by the parent to drive the feedback selector; they never enter an optimizer update.
    pub development: Vec<Prompt>,
    /// Parent scores on `development`, one per prompt in the same order.
    pub parent_dev_scores: Vec<f64>,
    /// Candidate batch prompts; the feedback selector picks the child update sets from these.
    pub candidates: Vec<Prompt>,
    /// Positions in `candidates` used by the no-feedback update; the audit requires the leading `batch_examples` entries.
    pub without_feedback_indices: Vec<usize>,
    /// Positions in `candidates` chosen by the frozen development feedback.
    pub with_feedback_indices: Vec<usize>,
    /// Present only when the external trainer consumed a catalog selection proposal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal_digest: Option<String>,
}

/// Declared condition of one last-write memory study: cue scale, four checkpoints, receipts and held-out prompts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetrievalCase {
    /// Finite multiplier on the terminal cue before the second gain; shared by every checkpoint of the case.
    pub hint_scale: f64,
    /// Starting checkpoint of the warmup step: no parent and zero observed examples.
    pub initial: Checkpoint,
    /// Checkpoint after the warmup step; the reference behaviour all comparisons start from.
    pub parent: Checkpoint,
    /// Child updated from `parent` on the leading batch of candidates, with no feedback selection.
    pub without_feedback: Checkpoint,
    /// Child updated from `parent` on the feedback-selected batch.
    pub with_feedback: Checkpoint,
    /// Receipts that must explain every update of the three checkpoints.
    pub training: TrainingReceipt,
    /// Held-out prompts; every entry is measured under all arms, while `probe_index` only picks the blind trial.
    pub held_out: Vec<Prompt>,
    /// Blind model-output questions refer to this row; all rows are measured regardless.
    pub probe_index: usize,
}

#[derive(Debug, Clone, Copy)]
enum Arm {
    Intact,
    MaskHint,
    MaskKv,
}

impl Arm {
    const ALL: [Self; 3] = [Self::Intact, Self::MaskHint, Self::MaskKv];

    fn name(self) -> &'static str {
        match self {
            Self::Intact => "intact",
            Self::MaskHint => "mask_hint",
            Self::MaskKv => "mask_kv",
        }
    }
}

impl RetrievalCase {
    /// Identity of the physical study, independent of names, training metadata, probe choice
    /// and presentation order. The order of writes *within* a prompt remains significant.
    pub(super) fn condition_digest(&self) -> Result<String, String> {
        let mut prompts: Vec<_> = self.held_out.iter().collect();
        prompts.sort_unstable();
        let weights = [
            self.parent.weights,
            self.without_feedback.weights,
            self.with_feedback.weights,
        ];
        if !self.hint_scale.is_finite() || weights.iter().flatten().any(|w| !w.is_finite()) {
            return Err("nonfinite retrieval condition".into());
        }
        super::digest(&(
            "last-write-kv/v1",
            self.hint_scale,
            weights,
            prompts,
            Arm::ALL.map(Arm::name),
        ))
    }
}

/// Readout of the frozen forward pass under one intervention arm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Response {
    /// Binary64 score before sign comparison; its sign, not its magnitude, is the decision.
    pub score: f64,
    /// -1 or +1; zero denotes an exact model tie, not an imputed task label.
    pub decision: i8,
}

/// The same prompt read under the three arms of the physical graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Interventions {
    /// Both branches active: key/value memory and terminal cue.
    pub intact: Response,
    /// Cue branch disconnected before summation; the memory branch still reads the query key.
    pub mask_hint: Response,
    /// Memory branch disconnected before summation; the cue still contributes.
    pub mask_kv: Response,
}

/// One held-out prompt measured under all three arms for each of the three checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RetrievalRow {
    /// The held-out prompt that every checkpoint replays.
    pub input: Prompt,
    /// Task answer read from the last write at `query`; -1 or +1.
    pub task_value: i8,
    /// Number of writes addressing `query`; the last of them decides `task_value`.
    pub match_count: usize,
    /// Readings of the warmup checkpoint under the three arms.
    pub parent: Interventions,
    /// Readings of the no-feedback child under the three arms.
    pub without_feedback: Interventions,
    /// Readings of the feedback child under the three arms.
    pub with_feedback: Interventions,
}

/// Intact-model hit counts on exactly the same subgroup. Raw masked scores are in `rows`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PairedHits {
    /// Held-out rows in this subgroup; agreement and conflict partition the measured set.
    pub examples: usize,
    /// Rows whose intact parent decision equals the task value.
    pub parent_hits: usize,
    /// Rows whose intact no-feedback decision equals the task value.
    pub without_feedback_hits: usize,
    /// Rows whose intact feedback decision equals the task value.
    pub with_feedback_hits: usize,
}

/// Measured record of one case; the report carries it beside the blind trials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RetrievalReading {
    /// Identity of the physical condition: hint scale, three gains, sorted held-out set and arm names.
    pub condition_digest: String,
    /// Provenance of the training receipt this reading was audited against.
    pub training_provenance: String,
    /// State identity of the warmup checkpoint.
    pub parent_state_id: String,
    /// State identity of the no-feedback child checkpoint.
    pub without_feedback_state_id: String,
    /// State identity of the feedback child checkpoint.
    pub with_feedback_state_id: String,
    /// Presentations counted in the warmup checkpoint's own batch, excluding its ancestry.
    pub warmup_examples: usize,
    /// Candidate prompts offered to the two child updates.
    pub candidate_examples: usize,
    /// Extra parent forwards used by the feedback selector only (not optimizer examples).
    pub parent_dev_examples: usize,
    /// Development prompts whose intact parent decision missed the task value; the feedback selector consumes this count.
    pub parent_dev_misses: usize,
    /// Presentations counted in the no-feedback child.
    pub without_feedback_examples: usize,
    /// Presentations counted in the feedback child.
    pub with_feedback_examples: usize,
    /// Subgroup whose terminal cue equals the task value.
    pub agreement: PairedHits,
    /// Subgroup whose terminal cue differs from the task value.
    pub conflict: PairedHits,
    /// Per-prompt rows in `held_out` order; the blind probe row sits at `probe_index`.
    pub rows: Vec<RetrievalRow>,
}

fn sign(score: f64) -> i8 {
    if score > 0.0 {
        1
    } else if score < 0.0 {
        -1
    } else {
        0
    }
}

/// The physical graph. The query activates a hard overwrite gate on each prior token;
/// masking disconnects that branch BEFORE summation. No task label enters the forward.
fn forward(w: [f64; 2], p: &Prompt, scale: f64, arm: Arm) -> Result<Response, String> {
    let mut mem = 0.0;
    if !matches!(arm, Arm::MaskKv) {
        for (&key, &value) in p.keys.iter().zip(&p.values) {
            if key == p.query {
                mem = f64::from(value);
            }
        }
    }
    let cue = if matches!(arm, Arm::MaskHint) {
        0.0
    } else {
        scale * f64::from(p.hint)
    };
    let score = w[0] * mem + w[1] * cue;
    if !score.is_finite() {
        return Err("nonfinite frozen retrieval forward".into());
    }
    Ok(Response {
        score,
        decision: sign(score),
    })
}

fn measure(w: [f64; 2], p: &Prompt, scale: f64) -> Result<Interventions, String> {
    Ok(Interventions {
        intact: forward(w, p, scale, Arm::Intact)?,
        mask_hint: forward(w, p, scale, Arm::MaskHint)?,
        mask_kv: forward(w, p, scale, Arm::MaskKv)?,
    })
}

fn state_id(weights: [f64; 2], scale: f64) -> Result<String, String> {
    let mut bytes = b"last-write-kv/v1\0".to_vec();
    for x in [scale, weights[0], weights[1]] {
        if !x.is_finite() {
            return Err("nonfinite checkpoint".into());
        }
        bytes.extend_from_slice(&x.to_be_bytes());
    }
    Ok(atlas_digest::sha256_prefixed(&bytes))
}

impl Checkpoint {
    fn verify(&self, scale: f64, parent: Option<&str>, seen: usize) -> Result<(), String> {
        if self.state_id != state_id(self.weights, scale)?
            || self.parent_state_id.as_deref() != parent
            || self.examples_seen != seen
        {
            return Err(
                "retrieval checkpoint state ID, ancestry or observed example count mismatch".into(),
            );
        }
        Ok(())
    }
}

/// Verify a supplied pair, never produce a checkpoint. For half squared error, the
/// certificate checks both normal-equation residual coordinates at the frozen source.
/// Compare the documented binary64 expression exactly; the fixture is dyadic.
fn verify_receipt<'a>(
    before: &Checkpoint,
    after: &Checkpoint,
    rate: f64,
    scale: f64,
    rows: impl Iterator<Item = &'a Prompt>,
) -> Result<(), String> {
    let mut sums = [0.0, 0.0];
    let mut n = 0usize;
    for row in rows {
        let y = f64::from(row.task_value()?);
        let cue = scale * f64::from(row.hint);
        let residual = before.weights[0] * y + before.weights[1] * cue - y;
        sums[0] += residual * y;
        sums[1] += residual * cue;
        n += 1;
    }
    after.verify(scale, Some(&before.state_id), n)?;
    if n == 0
        || !rate.is_finite()
        || rate <= 0.0
        || sums
            .iter()
            .enumerate()
            .any(|(j, sum)| before.weights[j] - rate * (sum / n as f64) != after.weights[j])
    {
        return Err("training inputs do not witness supplied retrieval checkpoint".into());
    }
    Ok(())
}

impl RetrievalCase {
    fn probe_request(&self) -> feedback::ProbeRequest {
        feedback::ProbeRequest {
            schema: feedback::SCHEMA_PROBE_REQUEST.into(),
            parent_weights: self.parent.weights,
            parent_state_id: self.parent.state_id.clone(),
            hint_scale: self.hint_scale,
            development: self.training.development.clone(),
            candidates: self.training.candidates.clone(),
            batch_examples: self.training.batch_examples,
            provenance: self.training.provenance.clone(),
        }
    }

    /// This verifier has no training command. It only accepts already supplied model states.
    fn audit(&self) -> Result<usize, String> {
        let t = &self.training;
        if t.provenance.trim().is_empty()
            || t.optimizer != "one-mean-gradient-step/half-squared-error-v1"
            || !self.hint_scale.is_finite()
            || t.development.is_empty()
            || t.development.len() != t.parent_dev_scores.len()
            || t.batch_examples == 0
            || t.batch_examples > t.candidates.len()
            || self.probe_index >= self.held_out.len()
        {
            return Err(
                "missing or inconsistent retrieval reference, optimizer receipt, budget or probe"
                    .into(),
            );
        }
        // No key (including a distractor) may cross these four partitions. Cosmetic split
        // labels or a renamed copy of a development probe are not held-out mappings.
        let mut used_keys = BTreeSet::new();
        for rows in [&t.warmup, &t.development, &t.candidates, &self.held_out] {
            let mut domain = BTreeSet::new();
            for p in rows {
                p.task_value()?;
                domain.extend(p.keys.iter().copied());
            }
            if !domain.is_disjoint(&used_keys) {
                return Err("retrieval keys cross a data partition".into());
            }
            used_keys.extend(domain);
        }
        if self.held_out.iter().collect::<BTreeSet<_>>().len() != self.held_out.len() {
            return Err("duplicate held-out retrieval prompt".into());
        }
        let s = self.hint_scale;
        self.initial.verify(s, None, 0)?;
        verify_receipt(
            &self.initial,
            &self.parent,
            t.parent_rate,
            s,
            t.warmup.iter(),
        )?;
        // Replay the same read-only kernel as the public port. An absent digest is
        // explicitly the legacy local-selection path, not evidence of a catalog call.
        let proposal = feedback::propose(&self.probe_request())?;
        if t.proposal_digest
            .as_ref()
            .is_some_and(|d| d != &proposal.proposal_digest)
        {
            return Err("retrieval training receipt not bound to this probe proposal".into());
        }
        if t.parent_dev_scores
            .iter()
            .copied()
            .ne(proposal.observations.iter().map(|r| r.score))
            || t.without_feedback_indices
                .iter()
                .copied()
                .ne(0..t.batch_examples)
            || t.with_feedback_indices != proposal.indices
        {
            return Err(
                "retrieval scores or selected batch not explained by frozen development feedback"
                    .into(),
            );
        }
        let n_misses = proposal.observations.iter().filter(|r| r.missed).count();
        for (child, indices) in [
            (&self.without_feedback, &t.without_feedback_indices),
            (&self.with_feedback, &t.with_feedback_indices),
        ] {
            verify_receipt(
                &self.parent,
                child,
                t.update_rate,
                s,
                indices.iter().map(|&i| &t.candidates[i]),
            )?;
        }
        Ok(n_misses)
    }
}

/// Competing *positive pure-path* forecasts of the model decision, not the task label or
/// a copy of a measured score. This function cannot see the weights, receipts, split, or
/// judge. Negative/mixed gains can defeat BOTH proposals; those misses are legitimate.
fn questions(p: &Prompt) -> Result<Vec<Question>, String> {
    let index = p
        .keys
        .iter()
        .rposition(|k| *k == p.query)
        .ok_or("missing forecast key")?;
    let kv = f64::from(*p.values.get(index).ok_or("missing forecast value")?);
    let mut out = Vec::new();
    for role in ["parent", "without_feedback", "with_feedback"] {
        for arm in Arm::ALL {
            let predict = |theory: &str, v| Hypothesis {
                theory: theory.into(),
                prediction: Answer::Value(v),
            };
            out.push(Question {
                target: format!("retrieval.{role}.{}", arm.name()),
                hypotheses: vec![
                    predict("kv_only", if matches!(arm, Arm::MaskKv) { 0.0 } else { kv }),
                    predict(
                        "terminal_hint_only",
                        if matches!(arm, Arm::MaskHint) {
                            0.0
                        } else {
                            f64::from(p.hint)
                        },
                    ),
                ],
            });
        }
    }
    Ok(out)
}

/// Audit the declared case against the frozen kernel and measure every held-out prompt; returns the reading plus the probe's blind trials.
pub fn study(spec: &RetrievalCase) -> Result<(RetrievalReading, Vec<Trial>), String> {
    let parent_dev_misses = spec.audit()?;
    let questions = questions(&spec.held_out[spec.probe_index])?;
    let mut rows = Vec::with_capacity(spec.held_out.len());
    let mut agreement = PairedHits::default();
    let mut conflict = PairedHits::default();
    for p in &spec.held_out {
        let task_value = p.task_value()?;
        let run = |state: &Checkpoint| measure(state.weights, p, spec.hint_scale);
        let row = RetrievalRow {
            input: p.clone(),
            task_value,
            match_count: p.keys.iter().filter(|&&k| k == p.query).count(),
            parent: run(&spec.parent)?,
            without_feedback: run(&spec.without_feedback)?,
            with_feedback: run(&spec.with_feedback)?,
        };
        let counts = if p.hint == task_value {
            &mut agreement
        } else {
            &mut conflict
        };
        counts.examples += 1;
        counts.parent_hits += usize::from(row.parent.intact.decision == task_value);
        counts.without_feedback_hits +=
            usize::from(row.without_feedback.intact.decision == task_value);
        counts.with_feedback_hits += usize::from(row.with_feedback.intact.decision == task_value);
        rows.push(row);
    }
    let probe = &rows[spec.probe_index];
    let measured = [&probe.parent, &probe.without_feedback, &probe.with_feedback]
        .into_iter()
        .flat_map(|arms| [arms.intact, arms.mask_hint, arms.mask_kv]);
    let trials = questions
        .into_iter()
        .zip(measured)
        .map(|(question, response)| Trial {
            question,
            truth: Answer::Value(f64::from(response.decision)),
        })
        .collect();
    let reading = RetrievalReading {
        condition_digest: spec.condition_digest()?,
        training_provenance: spec.training.provenance.clone(),
        parent_state_id: spec.parent.state_id.clone(),
        without_feedback_state_id: spec.without_feedback.state_id.clone(),
        with_feedback_state_id: spec.with_feedback.state_id.clone(),
        warmup_examples: spec.parent.examples_seen,
        candidate_examples: spec.training.candidates.len(),
        parent_dev_examples: spec.training.development.len(),
        parent_dev_misses,
        without_feedback_examples: spec.without_feedback.examples_seen,
        with_feedback_examples: spec.with_feedback.examples_seen,
        agreement,
        conflict,
        rows,
    };
    Ok((reading, trials))
}

#[cfg(test)]
mod tests;
