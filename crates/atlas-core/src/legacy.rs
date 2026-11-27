//! 旧版协议产物的**只读**契约。
//!
//! `atlas.bundle/1` / `atlas.snapshot/1` 与 `/2` 的差别是结构性的：
//! `/1` 的 bundle 可以没有 `value`（元数据记录），snapshot 的 `bundles`
//! 是 key 数组而不是 digest 映射。拿 `/2` schema 去校验 `/1` 会把
//! 合法旧产物判死 —— 那是缩小范围。这里给出 old-version 的独立类型，
//! 只用于识别与校验，不参与新写入；新写入仍由 `/2` 类型负责。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{Axis, BundleKind, Caliber, Provenance, Unit, ValueRef};

/// `atlas.bundle/1`：`value` 可选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BundleMetaV1 {
    /// 格式版本（`atlas.bundle/1`）。
    pub schema: String,
    /// bundle key。
    pub key: String,
    /// 形状类别。
    pub kind: BundleKind,
    /// 单位。
    pub unit: Unit,
    /// 轴集合。
    #[serde(default)]
    pub axes: BTreeMap<String, Axis>,
    /// 口径。
    pub caliber: Caliber,
    /// 溯源。
    pub provenance: Provenance,
    /// 自由元信息。
    #[serde(default)]
    pub meta: Map<String, Value>,
    /// 值；`/1` 允许缺失（训练前后的元数据记录就是这样）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
}

/// `atlas.snapshot/1`：`bundles` 是 key 数组。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotManifestV1 {
    /// 格式版本（`atlas.snapshot/1`）。
    pub schema: String,
    /// 快照 id。
    pub snapshot_id: String,
    /// 创建时间。
    pub created: String,
    /// 模型摘要。
    #[serde(default)]
    pub model: Map<String, Value>,
    /// bundle 数量。
    pub n_bundles: u64,
    /// bundle key 列表（`/1` 的线上形状）。
    pub bundles: Vec<String>,
}

/// 生成 `atlas.bundle/1` 的 schema。
pub fn schema_bundle_v1() -> Value {
    serde_json::to_value(schemars::schema_for!(BundleMetaV1)).unwrap_or(Value::Null)
}

/// 生成 `atlas.snapshot/1` 的 schema。
pub fn schema_snapshot_v1() -> Value {
    serde_json::to_value(schemars::schema_for!(SnapshotManifestV1)).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests;
