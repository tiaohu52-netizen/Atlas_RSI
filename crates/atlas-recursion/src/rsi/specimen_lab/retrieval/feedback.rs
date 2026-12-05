//! A read-only proposal from a frozen parent. No seed, warmup, child, or held-out port.
use super::{forward, state_id, Arm, Prompt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Versioned identifier of a selection probe request.
pub const SCHEMA_PROBE_REQUEST: &str = "atlas.retrieval_probe_request/1";
/// Schema identifier written into every selection proposal.
pub const SCHEMA_SELECTION_PROPOSAL: &str = "atlas.retrieval_selection_proposal/1";

/// Frozen parent plus the development and candidate pools a selection reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeRequest {
    /// Request schema; the proposal only accepts `SCHEMA_PROBE_REQUEST`.
    pub schema: String,
    /// The frozen parent's two gains, in the order matching value then scaled cue.
    pub parent_weights: [f64; 2],
    /// State identity of that parent; must equal the digest of `parent_weights` and `hint_scale`.
    pub parent_state_id: String,
    /// Cue multiplier used when scoring development and candidate prompts.
    pub hint_scale: f64,
    /// Development prompts scored once to identify which kinds of miss to cover.
    pub development: Vec<Prompt>,
    /// Ordered candidate pool the selection draws from.
    pub candidates: Vec<Prompt>,
    /// Number of candidates the selection must propose; at most the pool size.
    pub batch_examples: usize,
    /// Free-form provenance of the probe; must be non-empty.
    pub provenance: String,
}

/// One development prompt's parent reading, classified against its task value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DevObservation {
    /// Position of this row in `ProbeRequest::development`.
    pub index: usize,
    /// Task answer read from the prompt's last write; -1 or +1.
    pub task_value: i8,
    /// Frozen parent score before sign comparison.
    pub score: f64,
    /// Sign of `score`; zero denotes a tie.
    pub decision: i8,
    /// Whether the prompt's terminal cue differs from its task value.
    pub conflict: bool,
    /// Whether the parent decision differs from the task value.
    pub missed: bool,
}

/// Work actually spent producing a proposal, in counted units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeWork {
    /// Parent forward passes spent, one per development prompt.
    pub parent_forwards: usize,
    /// Task labels read to identify candidate strata, not candidate model forwards.
    pub candidates_examined: usize,
    /// Candidates proposed; equals the number of selected indices.
    pub proposed_examples: usize,
}

/// Read-only selection derived from one frozen parent and its pools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionProposal {
    /// Schema identifier; fixed to `SCHEMA_SELECTION_PROPOSAL`.
    pub schema: String,
    /// Authority tag of the artifact; a proposal never acts as a decision.
    pub authority: String,
    /// The request this proposal answers, copied verbatim.
    pub request: ProbeRequest,
    /// Digest of `request`; binds the proposal to its inputs.
    pub request_digest: String,
    /// State identity of the parent the observations came from.
    pub parent_state_id: String,
    /// Each row is bound by index to `request.development` in input order.
    pub observations: Vec<DevObservation>,
    /// Index into the supplied ordered pool; no training is performed by this operation.
    pub indices: Vec<usize>,
    /// Counted work spent on this proposal.
    pub work: ProbeWork,
    /// Digest over the whole proposal; `violations` recomputes it.
    pub proposal_digest: String,
}

// Cross-language digest preimages are UTF-8 compact JSON arrays (no maps or floats).
// IEEE-754 bit patterns are unsigned integers; neither key order nor dtoa is an ABI.
fn prompt_words(p: &Prompt) -> (&[u32], &[i8], u32, i8) {
    (&p.keys, &p.values, p.query, p.hint)
}

impl ProbeRequest {
    fn digest(&self) -> Result<String, String> {
        super::super::digest(&(
            &self.schema,
            &self.parent_state_id,
            self.hint_scale.to_bits(),
            self.parent_weights.map(f64::to_bits),
            self.development
                .iter()
                .map(prompt_words)
                .collect::<Vec<_>>(),
            self.candidates.iter().map(prompt_words).collect::<Vec<_>>(),
            self.batch_examples,
            &self.provenance,
        ))
    }
}

impl SelectionProposal {
    fn digest(&self) -> Result<String, String> {
        let observations: Vec<_> = self
            .observations
            .iter()
            .map(|r| {
                (
                    r.index,
                    r.task_value,
                    r.score.to_bits(),
                    r.decision,
                    r.conflict,
                    r.missed,
                )
            })
            .collect();
        let work = (
            self.work.parent_forwards,
            self.work.candidates_examined,
            self.work.proposed_examples,
        );
        super::super::digest(&(
            &self.schema,
            &self.authority,
            &self.request_digest,
            &self.parent_state_id,
            observations,
            &self.indices,
            work,
        ))
    }
}

/// Score the development prompts on the frozen parent and propose an ordered candidate batch covering the observed miss strata.
pub fn propose(request: &ProbeRequest) -> Result<SelectionProposal, String> {
    if request.schema != SCHEMA_PROBE_REQUEST
        || request.provenance.trim().is_empty()
        || request.development.is_empty()
        || request.batch_examples == 0
        || request.batch_examples > request.candidates.len()
        || state_id(request.parent_weights, request.hint_scale)? != request.parent_state_id
    {
        return Err(
            "invalid retrieval probe schema, provenance, frozen parent or selection budget".into(),
        );
    }
    let mut missed = BTreeSet::new();
    let mut dev_keys = BTreeSet::new();
    let mut observations = Vec::with_capacity(request.development.len());
    for (index, p) in request.development.iter().enumerate() {
        let task_value = p.task_value()?;
        dev_keys.extend(p.keys.iter().copied());
        let response = forward(request.parent_weights, p, request.hint_scale, Arm::Intact)?;
        let conflict = task_value != p.hint;
        let wrong = task_value != response.decision;
        if wrong {
            missed.insert(conflict);
        }
        observations.push(DevObservation {
            index,
            task_value,
            score: response.score,
            decision: response.decision,
            conflict,
            missed: wrong,
        });
    }
    let mut preferred = Vec::new();
    let mut remaining = Vec::new();
    for (index, p) in request.candidates.iter().enumerate() {
        if p.keys.iter().any(|k| dev_keys.contains(k)) {
            return Err("retrieval development keys occur in candidate pool".into());
        }
        let conflict = p.task_value()? != p.hint;
        if missed.contains(&conflict) {
            preferred.push(index);
        } else {
            remaining.push(index);
        }
    }
    let indices: Vec<_> = preferred
        .into_iter()
        .chain(remaining)
        .take(request.batch_examples)
        .collect();
    let work = ProbeWork {
        parent_forwards: observations.len(),
        candidates_examined: request.candidates.len(),
        proposed_examples: indices.len(),
    };
    let mut out = SelectionProposal {
        schema: SCHEMA_SELECTION_PROPOSAL.into(),
        authority: "proposal".into(),
        request: request.clone(),
        request_digest: request.digest()?,
        parent_state_id: request.parent_state_id.clone(),
        observations,
        indices,
        work,
        proposal_digest: String::new(),
    };
    out.proposal_digest = out.digest()?;
    Ok(out)
}

/// Replay the proposal from its request and report any difference in evidence, indices, work or digest.
pub fn violations(proposal: &SelectionProposal) -> Vec<String> {
    match propose(&proposal.request) {
        Ok(replayed)
            if &replayed == proposal
                && proposal.digest().ok().as_ref() == Some(&proposal.proposal_digest) =>
        {
            Vec::new()
        }
        Ok(_) => vec![
            "retrieval proposal differs from the frozen probe, evidence, indices, work or digest"
                .into(),
        ],
        Err(reason) => vec![reason],
    }
}
