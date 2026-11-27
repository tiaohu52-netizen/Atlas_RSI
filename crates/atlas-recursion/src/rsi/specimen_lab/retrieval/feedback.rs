//! A read-only proposal from a frozen parent. No seed, warmup, child, or held-out port.
use super::{forward, state_id, Arm, Prompt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SCHEMA_PROBE_REQUEST: &str = "atlas.retrieval_probe_request/1";
pub const SCHEMA_SELECTION_PROPOSAL: &str = "atlas.retrieval_selection_proposal/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeRequest {
    pub schema: String,
    pub parent_weights: [f64; 2],
    pub parent_state_id: String,
    pub hint_scale: f64,
    pub development: Vec<Prompt>,
    pub candidates: Vec<Prompt>,
    pub batch_examples: usize,
    pub provenance: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DevObservation {
    pub index: usize,
    pub task_value: i8,
    pub score: f64,
    pub decision: i8,
    pub conflict: bool,
    pub missed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeWork {
    pub parent_forwards: usize,
    /// Task labels read to identify candidate strata, not candidate model forwards.
    pub candidates_examined: usize,
    pub proposed_examples: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionProposal {
    pub schema: String,
    pub authority: String,
    pub request: ProbeRequest,
    pub request_digest: String,
    pub parent_state_id: String,
    /// Each row is bound by index to `request.development` in input order.
    pub observations: Vec<DevObservation>,
    /// Index into the supplied ordered pool; no training is performed by this operation.
    pub indices: Vec<usize>,
    pub work: ProbeWork,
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
