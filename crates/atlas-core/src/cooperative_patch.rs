//! Portable, byte-exact record of an explicitly adopted cooperative edit.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Content-addressed patch payload in model parameter coordinates.
pub const SCHEMA_COOPERATIVE_PATCH: &str = "atlas.cooperative_patch/1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Content-addressed record of one cooperative edit: the parameter blocks written, the history it extends, and the proposal it came from.
pub struct CooperativePatch {
    /// Contract identifier; the cooperative patch schema on every patch this crate writes.
    pub schema: String,
    /// SHA-256 of the canonical object with this field omitted.
    pub id: String,
    /// Exact fingerprint of the initial named weights, buffers and aliases.
    pub base_model_digest: String,
    /// Content identities of the ordered update history.
    pub parent_chain: String,
    /// Content identity of the update history after this patch is applied.
    pub child_chain: String,
    /// Identity of the proposal adopted at the source session.
    pub proposal: String,
    /// Changed blocks in stored order; each block carries its own before and after digests.
    pub blocks: Vec<PatchBlock>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// One contiguous region of a named parameter that this patch rewrites.
pub struct PatchBlock {
    /// Block identity, unique within the enclosing patch and used to address it in receipts.
    pub id: String,
    /// Name of the parameter the block belongs to, as the model manifest names it.
    pub parameter: String,
    /// Half-open row range inside the named parameter.
    pub rows: [usize; 2],
    /// Half-open column range inside the named parameter.
    pub cols: [usize; 2],
    /// Storage dtype of the block bytes, such as `f32` or `bf16`.
    pub dtype: String,
    /// Digest of the block bytes before the rewrite.
    pub before_digest: String,
    /// Digest of the block bytes after the rewrite.
    pub after_digest: String,
    /// Standard base64 of little-endian, logical row-major stored tensor bytes.
    pub data: String,
}
