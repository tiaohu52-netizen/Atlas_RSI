//! 规划缓存与索引快照：把「同一 catalog + 同一目标 + 同一绑定」的规划结果
//! 落到磁盘，避免重复求解；catalog 内容一变，摘要变，缓存整体失效。
//!
//! 三条边界：
//! - 键是 `(catalog_digest, target, bindings_digest, prefer)` 的精确哈希，
//!   不做「差不多就复用」；
//! - 索引是注册 operation 的投影（`read_only && deterministic` 的 by_output），
//!   不是第二份名单；持久化只存投影，加载时按 digest 校验；
//! - 内存上限同时约束条数与估算字节；语义字段变大时由 LRU 同步淘汰，
//!   单条超过总预算就拒绝入缓存，而不是悄悄超限。

use crate::plan::{plan_with_preferences, CapabilityPlan, OperationSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// 计划缓存的 schema id。
pub const SCHEMA_PLAN_CACHE: &str = "atlas.plan_cache/1";
/// 规划索引快照的 schema id。
pub const SCHEMA_PLAN_INDEX: &str = "atlas.plan_index/1";

fn digest_bytes(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

fn digest_json<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_vec(value)
        .map(|bytes| digest_bytes(&bytes))
        .map_err(|error| format!("cannot canonicalize planning input: {error}"))
}

/// Content digest of the registered operation surface.
///
/// Any change to an id, port, constraint, output, or admission flag changes
/// the digest and therefore invalidates every cached plan.
pub fn catalog_digest(operations: &[OperationSpec]) -> String {
    let mut sorted: Vec<&OperationSpec> = operations.iter().collect();
    sorted.sort_by(|left, right| left.id.cmp(&right.id));
    digest_json(&sorted).unwrap_or_else(|_| "sha256:unserializable".into())
}

/// Content digest of caller-provided bindings; order-independent.
pub fn bindings_digest(bindings: &[String]) -> String {
    let mut sorted: Vec<&String> = bindings.iter().collect();
    sorted.sort();
    sorted.dedup();
    let joined = sorted
        .iter()
        .map(|item| item.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    digest_bytes(joined.as_bytes())
}

/// Exact cache key. No subsumption or normalization is applied here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlanCacheKey {
    /// Catalog content digest.
    pub catalog_digest: String,
    /// Wanted output schema.
    pub target: String,
    /// Content digest of the caller-provided input schemas.
    pub bindings_digest: String,
    /// Sorted preferred operation ids.
    pub prefer: Vec<String>,
}

impl PlanCacheKey {
    /// Build a key from raw planning inputs.
    pub fn new(catalog: &str, target: &str, bindings: &[String], prefer: &[String]) -> Self {
        let mut prefer: Vec<String> = prefer.iter().cloned().collect();
        prefer.sort();
        prefer.dedup();
        Self {
            catalog_digest: catalog.into(),
            target: target.into(),
            bindings_digest: bindings_digest(bindings),
            prefer,
        }
    }

    /// Stable digest used as the manifest key.
    pub fn digest(&self) -> String {
        digest_json(self).unwrap_or_else(|_| "sha256:unserializable".into())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct PlanCacheEntry {
    plan: CapabilityPlan,
    /// Digest of the cached plan, so a hand-edited entry is detectable.
    plan_digest: String,
    #[serde(default)]
    last_used: u64,
    /// Estimated bytes held by this entry (key + plan JSON).
    #[serde(default)]
    bytes: usize,
}

/// Persistent planning cache.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PlanCache {
    /// Schema id; must equal [`SCHEMA_PLAN_CACHE`].
    pub schema: String,
    /// Catalog digest this cache belongs to.
    pub catalog_digest: String,
    /// Monotone access counter for LRU.
    #[serde(default)]
    pub access_counter: u64,
    /// Maximum entries; 0 = unlimited.
    #[serde(default)]
    pub max_entries: usize,
    /// Maximum estimated bytes; 0 = unlimited.
    #[serde(default)]
    pub max_bytes: usize,
    /// Hit counter for reporting.
    #[serde(default)]
    pub hits: u64,
    /// Miss counter for reporting.
    #[serde(default)]
    pub misses: u64,
    #[serde(default)]
    entries: BTreeMap<String, PlanCacheEntry>,
}

impl PlanCache {
    /// Empty cache bound to one catalog digest.
    pub fn new(catalog_digest: &str, max_entries: usize, max_bytes: usize) -> Self {
        Self {
            schema: SCHEMA_PLAN_CACHE.into(),
            catalog_digest: catalog_digest.into(),
            access_counter: 0,
            max_entries,
            max_bytes,
            hits: 0,
            misses: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Load a snapshot; schema or catalog digest mismatch resets it.
    pub fn load(
        path: Option<&Path>,
        catalog_digest: &str,
        max_entries: usize,
        max_bytes: usize,
    ) -> Self {
        let Some(path) = path else {
            return Self::new(catalog_digest, max_entries, max_bytes);
        };
        if !path.exists() {
            return Self::new(catalog_digest, max_entries, max_bytes);
        }
        let Ok(bytes) = fs::read(path) else {
            return Self::new(catalog_digest, max_entries, max_bytes);
        };
        let Ok(mut cache) = serde_json::from_slice::<Self>(&bytes) else {
            return Self::new(catalog_digest, max_entries, max_bytes);
        };
        if cache.schema != SCHEMA_PLAN_CACHE || cache.catalog_digest != catalog_digest {
            return Self::new(catalog_digest, max_entries, max_bytes);
        }
        cache.max_entries = max_entries;
        cache.max_bytes = max_bytes;
        cache.evict();
        cache
    }

    /// Persist the snapshot.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| format!("cannot serialize plan cache: {error}"))?;
        fs::write(path, bytes)
            .map_err(|error| format!("cannot write plan cache {}: {error}", path.display()))
    }

    /// Number of cached plans.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Sum of the stored per-entry byte estimates.
    pub fn estimated_bytes(&self) -> usize {
        self.entries.values().map(|entry| entry.bytes).sum()
    }

    /// Whether a cache hit is possible without mutating counters.
    pub fn contains(&self, key: &PlanCacheKey) -> bool {
        self.entries.contains_key(&key.digest())
    }

    /// Look up a plan and refresh its LRU stamp.
    pub fn get(&mut self, key: &PlanCacheKey) -> Option<CapabilityPlan> {
        let digest = key.digest();
        self.access_counter += 1;
        let counter = self.access_counter;
        match self.entries.get_mut(&digest) {
            Some(entry) => {
                entry.last_used = counter;
                self.hits += 1;
                Some(entry.plan.clone())
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    /// Insert a plan, then enforce both LRU bounds.
    pub fn insert(&mut self, key: &PlanCacheKey, plan: CapabilityPlan) {
        let digest = key.digest();
        let plan_digest = digest_json(&plan).unwrap_or_else(|_| "sha256:unserializable".into());
        let bytes = serde_json::to_vec(key).map(|item| item.len()).unwrap_or(0)
            + serde_json::to_vec(&plan).map(|item| item.len()).unwrap_or(0);
        self.access_counter += 1;
        self.entries.insert(
            digest,
            PlanCacheEntry {
                plan,
                plan_digest,
                last_used: self.access_counter,
                bytes,
            },
        );
        self.evict();
    }

    /// Plan with cache: exact key hit first, otherwise solve and store.
    pub fn plan(
        &mut self,
        operations: &[OperationSpec],
        target: &str,
        bindings: &[String],
        prefer: &[String],
    ) -> CapabilityPlan {
        let key = PlanCacheKey::new(&self.catalog_digest, target, bindings, prefer);
        if let Some(plan) = self.get(&key) {
            return plan;
        }
        let bound: Vec<&str> = bindings.iter().map(String::as_str).collect();
        let preferred: Vec<&str> = prefer.iter().map(String::as_str).collect();
        let plan = plan_with_preferences(operations, &bound, target, &preferred);
        self.insert(&key, plan.clone());
        plan
    }

    /// Plan with cache over named values (T2-13).
    ///
    /// The key encodes each binding as `name=schema`; schema ids never contain
    /// `=`, so named and legacy key spaces cannot collide. Two requests with
    /// the same schemas but different value names are different keys.
    pub fn plan_named(
        &mut self,
        operations: &[OperationSpec],
        target: &str,
        bindings: &[crate::plan::NamedValue],
        prefer: &[String],
    ) -> CapabilityPlan {
        let encoded: Vec<String> = bindings
            .iter()
            .map(|value| format!("{}={}", value.name, value.schema))
            .collect();
        let key = PlanCacheKey::new(&self.catalog_digest, target, &encoded, prefer);
        if let Some(plan) = self.get(&key) {
            return plan;
        }
        let preferred: Vec<&str> = prefer.iter().map(String::as_str).collect();
        let plan = crate::plan::plan_named(operations, bindings, target, &preferred);
        self.insert(&key, plan.clone());
        plan
    }

    /// Verify that a cached plan still matches its recorded digest.
    pub fn verify(&self) -> Vec<String> {
        let mut messages = Vec::new();
        if self.schema != SCHEMA_PLAN_CACHE {
            messages.push(format!(
                "schema 必须是 {SCHEMA_PLAN_CACHE}，得到 {}",
                self.schema
            ));
        }
        for (key, entry) in &self.entries {
            let digest = digest_json(&entry.plan).unwrap_or_else(|_| "sha256:unserializable".into());
            if digest != entry.plan_digest {
                messages.push(format!("缓存条目 `{key}` 的计划内容与 digest 不一致"));
            }
        }
        messages
    }

    fn evict(&mut self) {
        let over_entries = self.max_entries > 0 && self.entries.len() > self.max_entries;
        let over_bytes = self.max_bytes > 0 && self.estimated_bytes() > self.max_bytes;
        if !over_entries && !over_bytes {
            return;
        }
        let mut order: Vec<(String, u64)> = self
            .entries
            .iter()
            .map(|(key, entry)| (key.clone(), entry.last_used))
            .collect();
        order.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
        for (key, _) in order {
            if (self.max_entries == 0 || self.entries.len() <= self.max_entries)
                && (self.max_bytes == 0 || self.estimated_bytes() <= self.max_bytes)
            {
                break;
            }
            self.entries.remove(&key);
        }
    }
}

/// Inverted index `output schema -> operation ids`, built from the same
/// registration data the planner uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlanIndex {
    /// Schema id; must equal [`SCHEMA_PLAN_INDEX`].
    pub schema: String,
    /// Catalog digest this projection belongs to.
    pub catalog_digest: String,
    /// Number of operations admitted into the projection.
    #[serde(default)]
    pub operations: usize,
    /// Sorted operation ids per output schema.
    #[serde(default)]
    pub by_output: BTreeMap<String, Vec<String>>,
}

impl PlanIndex {
    /// Build the projection from declarations.
    pub fn from_operations(catalog_digest: &str, operations: &[OperationSpec]) -> Self {
        let mut by_output: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut admitted = 0usize;
        for operation in operations {
            if !operation.read_only || !operation.deterministic {
                continue;
            }
            by_output
                .entry(operation.output_schema.clone())
                .or_default()
                .push(operation.id.clone());
            admitted += 1;
        }
        for ids in by_output.values_mut() {
            ids.sort();
            ids.dedup();
        }
        Self {
            schema: SCHEMA_PLAN_INDEX.into(),
            catalog_digest: catalog_digest.into(),
            operations: admitted,
            by_output,
        }
    }

    /// Load a snapshot; schema or digest mismatch yields `None`.
    pub fn load(path: &Path, catalog_digest: &str) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        let index: Self = serde_json::from_slice(&bytes).ok()?;
        if index.schema != SCHEMA_PLAN_INDEX || index.catalog_digest != catalog_digest {
            return None;
        }
        Some(index)
    }

    /// Persist the projection.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| format!("cannot serialize plan index: {error}"))?;
        fs::write(path, bytes)
            .map_err(|error| format!("cannot write plan index {}: {error}", path.display()))
    }

    /// Operations that declare this output schema.
    pub fn lookup(&self, schema: &str) -> &[String] {
        self.by_output.get(schema).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Whether a rebuilt projection equals this snapshot.
    pub fn matches(&self, operations: &[OperationSpec]) -> bool {
        self == &Self::from_operations(&self.catalog_digest, operations)
    }
}

#[cfg(test)]
mod tests;
