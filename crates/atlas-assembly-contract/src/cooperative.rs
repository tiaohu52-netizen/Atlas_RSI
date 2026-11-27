//! Data contract of a bounded, explicitly authorized program of resident cooperative edits.
use std::path::PathBuf;
use atlas_core::cooperative_edit::CooperativeStudy;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use crate::InputValue;

pub const CYCLE_SCHEMA: &str = "atlas.cooperative_edit_cycle/1";

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum StudyInput {
    Study(CooperativeStudy),
    Binding(InputValue),
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CycleRequest {
    pub schema: String,
    pub id: String,
    pub goal: String,
    pub session: String,
    pub expected_revision: u64,
    pub expected_position: u64,
    /// A fresh sealed audit panel for each allowed adoption. Rounds execute in this order.
    pub rounds: Vec<StudyInput>,
    /// Total model passes authorized over all rounds, including rejected proposals.
    pub max_forwards: usize,
    pub max_backwards: usize,
    /// Persist replayable selected bytes in each accepted step. Requires a full fingerprint on open.
    #[serde(default)]
    pub save_patches: bool,
    pub store: Option<PathBuf>,
}
