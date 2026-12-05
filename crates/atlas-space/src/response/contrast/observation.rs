//! 观测口径：把「这次读数是在什么条件下取的」变成可比较的字段。
//!
//! 字段名与 worker / bundle 口径同名（`samples`、`eval_pos`、`invocation`、
//! `phase`、`cache_position`、`source_dtype`、`device`），这样一份对照读数
//! 落到 `atlas.compute compare` 时不需要第二套命名。
//!
//! 两条硬规则：
//!
//! - **缺失保留 `null`**：没有来源的字段不补默认值，也不省略键。省略的键在比较里
//!   等于「没声明」，而 `null` 明确表示「这一侧不知道」——两者都只能让结论停在
//!   `undetermined`，但 `null` 能被点名。
//! - **出处由产出路径决定，不由输入字段声明**：批次里写 `"origin": "witness"`
//!   没有任何作用（[`super::super::ResponseObservation`] 根本没有这个字段）。
//!   只有携带上游测量记录（[`ObservationWitness`]）的产出路径才算见证；
//!   当前没有生产者写这份记录，所以批次带来的口径最多是 `declared`。

use atlas_compute::ContextOrigin;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use schemars::JsonSchema;

use super::super::{ResponseObservation, ResponseSample};

/// 观测口径的固定键；与 worker / bundle 口径同名。
///
/// 顺序即报告里的键顺序，便于人读与逐字节比对。
pub(super) const CONTEXT_KEYS: [&str; 7] = [
    "samples",
    "eval_pos",
    "invocation",
    "phase",
    "cache_position",
    "source_dtype",
    "device",
];

/// 观测口径的上游测量记录。
///
/// **为什么需要单独记录**：口径字段一致只说明「两侧写了一样的话」。要让一句
/// 「两侧观测条件相同」站得住，口径必须能指回一份在取量当时写下的产物
/// （worker bundle 的 `caliber.extra`）。这里只记录**指向**哪份产物；
/// 产物本身是否真实执行过，仍需独立核对（与 bundle 的比较口径一致）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationWitness {
    /// 上游产物路径，由产出方给出。
    pub artifact: String,
    /// 该产物字节的 SHA-256。
    pub digest: String,
    /// 上游产物的 schema，例如 `atlas.bundle/2`。
    pub schema: String,
}

/// 报告记录的观测口径及其出处。
///
/// `conditions` 原样从批次声明里读出（缺失保持缺失），`origin` 由产出路径判定：
///
/// - 批次写了至少一个观测字段 ⇒ `declared`：能暴露冲突，不能证明相同；
/// - 批次没有观测块（含空块）⇒ `unknown`：连声明都没有；
/// - 有上游测量记录 ⇒ `witness`（生产者：`atlas response declare-source`，2026-11-16 接通）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContrastObservation {
    /// 观测条件取值；缺失保持缺失。
    #[serde(flatten)]
    pub conditions: ResponseObservation,
    /// 口径出处。
    #[serde(default)]
    pub origin: ContextOrigin,
    /// 上游测量记录；`origin = witness` 时必须存在。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<ObservationWitness>,
}

impl ContrastObservation {
    /// 由批次声明的观测块落成报告口径。
    ///
    /// 出处永远是 `declared` 或 `unknown`：批次是调用方写的产物，它自己说
    /// 「我来自见证」不构成见证。
    pub(super) fn from_declared(batch: Option<&ResponseObservation>) -> Self {
        let conditions = batch.cloned().unwrap_or_default();
        let origin = if conditions.has_facets() {
            ContextOrigin::Declared
        } else {
            ContextOrigin::Unknown
        };
        Self {
            conditions,
            origin,
            witness: None,
        }
    }

    /// 口径字段的 wire 形状；缺失的键写 `null`，不省略。
    pub(super) fn context_map(&self) -> Map<String, Value> {
        context_map(&self.conditions)
    }
}

/// 把观测条件写成固定的键集；缺失的键保留 `null`。
pub(super) fn context_map(conditions: &ResponseObservation) -> Map<String, Value> {
    let mut map = Map::new();
    if let Some(algorithm) = &conditions.batch_identity {
        map.insert("batch_identity".to_string(), json!(algorithm));
    }
    map.insert(
        "samples".to_string(),
        match &conditions.samples {
            Some(samples) => Value::Array(samples.iter().map(sample_value).collect()),
            None => Value::Null,
        },
    );
    map.insert(
        "eval_pos".to_string(),
        match &conditions.eval_pos {
            Some(positions) => json!({"selection": "explicit", "positions": positions}),
            None => Value::Null,
        },
    );
    map.insert(
        "invocation".to_string(),
        match conditions.invocation {
            Some(index) => json!({"selection": "index", "index": index}),
            None => Value::Null,
        },
    );
    map.insert(
        "phase".to_string(),
        conditions.phase.clone().map(Value::String).unwrap_or(Value::Null),
    );
    map.insert(
        "cache_position".to_string(),
        conditions
            .cache_position
            .map(|position| json!(position))
            .unwrap_or(Value::Null),
    );
    map.insert(
        "source_dtype".to_string(),
        conditions.dtype.clone().map(Value::String).unwrap_or(Value::Null),
    );
    map.insert(
        "device".to_string(),
        conditions.device.clone().map(Value::String).unwrap_or(Value::Null),
    );
    map
}

fn sample_value(sample: &ResponseSample) -> Value {
    json!({"index": sample.index, "token_sha256": sample.token_sha256,
           "batch_sha256": sample.batch_sha256})
}
