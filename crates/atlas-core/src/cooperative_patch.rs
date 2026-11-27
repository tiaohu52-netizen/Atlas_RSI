//! Portable, byte-exact record of an explicitly adopted cooperative edit.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Content-addressed patch payload in model parameter coordinates.
pub const SCHEMA_COOPERATIVE_PATCH: &str = "atlas.cooperative_patch/1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CooperativePatch {
    pub schema: String,
    /// SHA-256 of the canonical object with this field omitted.
    pub id: String,
    /// Exact fingerprint of the initial named weights, buffers and aliases.
    pub base_model_digest: String,
    /// Content identities of the ordered update history.
    pub parent_chain: String,
    pub child_chain: String,
    /// Identity of the proposal adopted at the source session.
    pub proposal: String,
    pub blocks: Vec<PatchBlock>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PatchBlock {
    pub id: String,
    pub parameter: String,
    pub rows: [usize; 2],
    pub cols: [usize; 2],
    pub dtype: String,
    pub before_digest: String,
    pub after_digest: String,
    /// Standard base64 of little-endian, logical row-major stored tensor bytes.
    pub data: String,
}
