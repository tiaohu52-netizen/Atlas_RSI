//! 缓存无关算法的 I/O 计数契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K45 裁决一致：一份输入端口与一份产物。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::cacheio::{CacheIoRequest, CacheIo};
use crate::{SCHEMA_CACHEIO_REQUEST, SCHEMA_CACHEIO};

/// Shared pure-forward observation cache entry (`atlas.forward_cache/1`).
pub const SCHEMA_FORWARD_CACHE: &str = "atlas.forward_cache/1";
/// Shared pure-forward observation cache plan (`atlas.forward_cache_plan/1`).
pub const SCHEMA_FORWARD_CACHE_PLAN: &str = "atlas.forward_cache_plan/1";

/// Shared pure-forward observation cache entry (`atlas.forward_cache/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ForwardCacheRecord {
    /// Contract schema ID (`atlas.forward_cache/1`).
    pub schema: String,
    /// Execution identity digest.
    #[serde(default)]
    pub execution_identity: Value,
    /// Additional cached forward entry metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Forward observation cache retention plan (`atlas.forward_cache_plan/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ForwardCachePlan {
    /// Contract schema ID (`atlas.forward_cache_plan/1`).
    pub schema: String,
    /// Plan payload fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// 可导出的契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = ["cacheio_request", "cacheio", "forward_cache", "forward_cache_plan"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("cacheio_request", SCHEMA_CACHEIO_REQUEST),
    ("cacheio", SCHEMA_CACHEIO),
    ("forward_cache", SCHEMA_FORWARD_CACHE),
    ("forward_cache_plan", SCHEMA_FORWARD_CACHE_PLAN),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "cacheio_request" => schema_for!(CacheIoRequest),
        "cacheio" => schema_for!(CacheIo),
        "forward_cache" => schema_for!(ForwardCacheRecord),
        "forward_cache_plan" => schema_for!(ForwardCachePlan),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
