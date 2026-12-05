//! Data contract of a bounded, explicitly authorized program of resident cooperative edits.
use std::path::PathBuf;
use atlas_core::cooperative_edit::CooperativeStudy;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use crate::InputValue;

/// Schema identifier for the cooperative edit cycle request and its ordered rounds.
pub const CYCLE_SCHEMA: &str = "atlas.cooperative_edit_cycle/1";

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
/// One round input: a whole cooperative study, or a binding of values the caller already produced.
pub enum StudyInput {
    /// A self-contained study the caller supplies for this round.
    Study(CooperativeStudy),
    /// An already-materialized input value bound for this round.
    Binding(InputValue),
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Request to run an ordered sequence of studies as one adoption cycle with its own budget.
pub struct CycleRequest {
    /// Contract identifier; the cycle schema constant on every request this crate accepts.
    pub schema: String,
    /// Caller-assigned cycle identity, carried into the proposal and patch receipts the cycle produces.
    pub id: String,
    /// The session goal these rounds pursue; copied into every round's study.
    pub goal: String,
    /// Session the cycle mutates; ownership and revision checks key on this identity.
    pub session: String,
    /// Revision the caller observed when composing the cycle; a mismatch rejects the cycle before any round runs.
    pub expected_revision: u64,
    /// Position the caller observed when composing the cycle; a mismatch rejects the cycle before any round runs.
    pub expected_position: u64,
    /// A fresh sealed audit panel for each allowed adoption. Rounds execute in this order.
    pub rounds: Vec<StudyInput>,
    /// Total model passes authorized over all rounds, including rejected proposals.
    pub max_forwards: usize,
    /// Total backward passes authorized over all rounds; an exhausted budget ends the cycle.
    pub max_backwards: usize,
    /// Persist replayable selected bytes in each accepted step. Requires a full fingerprint on open.
    #[serde(default)]
    pub save_patches: bool,
    /// Store directory receiving replayable patch bytes; absent keeps accepted patches out of storage.
    pub store: Option<PathBuf>,
}
