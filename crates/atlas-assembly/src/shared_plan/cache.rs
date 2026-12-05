//! Shared-plan cache manifest: entry shape, content digest, bounded persistence.
//!
//! The manifest is a JSON object keyed by the semantic key of a cell. Values,
//! provenance and semantic identities are all part of the byte estimate; the
//! LRU eviction loop lives in the executor and uses that estimate.

use crate::TypedValue;
use atlas_assembly_contract::shared_plan::SemanticIdentity;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Cache manifest schema.
pub const SCHEMA_SHARED_CACHE: &str = "atlas.shared_plan_cache/2";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CacheEntry {
    pub(crate) value: TypedValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provenance: Option<Value>,
    #[serde(default)]
    pub(crate) semantic: Option<SemanticIdentity>,
    #[serde(default)]
    pub(crate) last_used: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct CacheManifest {
    #[serde(default)]
    pub(crate) schema: String,
    #[serde(default)]
    pub(crate) code_version: String,
    #[serde(default)]
    pub(crate) access_counter: u64,
    #[serde(default)]
    pub(crate) entries: BTreeMap<String, CacheEntry>,
}

pub(crate) fn cache_entry_bytes(entry: &CacheEntry) -> usize {
    let value = serde_json::to_vec(&entry.value).map(|bytes| bytes.len()).unwrap_or(0);
    let provenance = entry
        .provenance
        .as_ref()
        .and_then(|value| serde_json::to_vec(value).ok())
        .map(|bytes| bytes.len())
        .unwrap_or(0);
    let semantic = entry
        .semantic
        .as_ref()
        .and_then(|value| serde_json::to_vec(value).ok())
        .map(|bytes| bytes.len())
        .unwrap_or(0);
    value + provenance + semantic
}

pub(crate) fn apply_code_version(cache: &mut CacheManifest, current: &str) {
    if current.is_empty() {
        return;
    }
    if cache.code_version != current {
        cache.entries.clear();
        cache.code_version = current.to_string();
    }
}

pub(crate) fn empty_cache() -> CacheManifest {
    CacheManifest {
        schema: SCHEMA_SHARED_CACHE.into(),
        code_version: option_env!("ATLAS_CODE_VERSION").unwrap_or("").into(),
        access_counter: 0,
        entries: BTreeMap::new(),
    }
}

pub(crate) fn digest_bytes(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

pub(crate) fn digest_json<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_vec(value)
        .map(|bytes| digest_bytes(&bytes))
        .map_err(|error| format!("cannot canonicalize cache input: {error}"))
}

pub(crate) fn status_name(status: &crate::ResultStatus) -> &'static str {
    use crate::ResultStatus;
    match status {
        ResultStatus::Ready => "ready",
        ResultStatus::NeedsInput => "needs_input",
        ResultStatus::NeedsComponent => "needs_component",
        ResultStatus::Undetermined => "undetermined",
        ResultStatus::Error => "error",
    }
}

pub(crate) fn load_cache(path: Option<&Path>) -> Result<CacheManifest, String> {
    let Some(path) = path else {
        return Ok(empty_cache());
    };
    if !path.exists() {
        return Ok(empty_cache());
    }
    let bytes = fs::read(path).map_err(|error| format!("cannot read cache {}: {error}", path.display()))?;
    let mut cache: CacheManifest = serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid cache {}: {error}", path.display()))?;
    if cache.schema.is_empty() {
        cache.schema = SCHEMA_SHARED_CACHE.into();
    }
    if cache.schema != SCHEMA_SHARED_CACHE {
        return Ok(empty_cache());
    }
    apply_code_version(
        &mut cache,
        option_env!("ATLAS_CODE_VERSION").unwrap_or(""),
    );
    cache.access_counter = cache.access_counter.wrapping_add(1);
    Ok(cache)
}

pub(crate) fn save_cache(path: Option<&Path>, cache: &CacheManifest) -> Result<(), String> {
    let Some(path) = path else { return Ok(()); };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| format!("cannot create cache dir: {error}"))?;
    }
    let bytes = serde_json::to_vec_pretty(cache).map_err(|error| format!("cannot serialize cache: {error}"))?;
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes).map_err(|error| format!("cannot write cache: {error}"))?;
    fs::rename(&temporary, path).map_err(|error| format!("cannot replace cache: {error}"))
}
