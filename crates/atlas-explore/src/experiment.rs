//! 干预请求与实验记录。

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as JsonValue};

use atlas_core::{Digest, ProbeKind, WorkerRequest, SCHEMA_PROTOCOL};

use super::*;

// ---------------------------------------------------------------------------
// §4 请求（PROTOCOL §1.1）
// ---------------------------------------------------------------------------

/// 发给 worker 的干预请求。
///
/// 字段与 PROTOCOL §1.1 的请求表一一对应，外加 `primitives`（原语组合）。
/// `op` 固定为 `intervene`（EXPLORE §2：Python 侧新增的一个 op）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterventionRequest {
    /// 模型 spec。
    pub model: String,
    /// 探针名（可选；`intervene` 下通常不给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeKind>,
    /// 顶层挂载物（与 `mount` 原语保持一致）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// 行 id 列表（空 = 用行集前 N 行）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<String>>,
    /// 每行前多少 token。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<u64>,
    /// 行集名（写进 caliber）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rowset: Option<String>,
    /// 原语组合。
    pub primitives: Vec<Primitive>,
}

impl InterventionRequest {
    /// 空请求（只有模型）。
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            probe: None,
            adapter: None,
            rows: None,
            cut: None,
            rowset: None,
            primitives: Vec::new(),
        }
    }

    /// 协议形态的 JSON（`op` 固定 `intervene`）。
    pub fn to_protocol_value(&self) -> JsonValue {
        let mut map: Map<String, JsonValue> = Map::new();
        map.insert("op".to_string(), json!("intervene"));
        map.insert("model".to_string(), json!(self.model));
        if let Some(probe) = &self.probe {
            map.insert("probe".to_string(), json!(probe));
        }
        if let Some(adapter) = &self.adapter {
            map.insert("adapter".to_string(), json!(adapter));
        }
        if let Some(rows) = &self.rows {
            map.insert("rows".to_string(), json!(rows));
        }
        if let Some(cut) = &self.cut {
            map.insert("cut".to_string(), json!(cut));
        }
        if let Some(rowset) = &self.rowset {
            map.insert("rowset".to_string(), json!(rowset));
        }
        map.insert("primitives".to_string(), json!(self.primitives));
        JsonValue::Object(map)
    }

    /// 协议形态的一行 NDJSON。
    pub fn to_protocol_line(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.to_protocol_value())?)
    }

    /// 折成 `probe` 形态的请求（atlas-core 的 `WorkerRequest`）。
    ///
    /// 为什么要有这个：`WorkerOp` 目前只有 probe / declare / ping，
    /// 没有 `intervene`。要发 `intervene` 就得给 atlas-core 加一个变体 ——
    /// 那是别的 crate 的事，本 crate 不越界改。
    /// 这个转换给「已经跑完干预、现在只想按探针取读数」的场合用。
    pub fn to_probe_request(&self) -> Result<WorkerRequest> {
        let probe = self.probe.clone().ok_or(ExploreError::MissingProbe)?;
        Ok(WorkerRequest {
            version: Some(atlas_core::worker_protocol_version().to_string()),
            op: atlas_core::WorkerOp::Probe,
            probe: Some(probe),
            model: self.model.clone(),
            adapter: self.adapter.clone(),
            rows: self.rows.clone(),
            cut: self.cut,
            rowset: self.rowset.clone(),
            plan: None,
            extensions: Default::default(),
        })
    }
}

// ---------------------------------------------------------------------------
// §5 实验记录
// ---------------------------------------------------------------------------

/// 证据：快照与差分的**内容寻址**摘要。
///
/// 存摘要而不是存文件：同一实验重跑得同一 digest ⇒ 可复算（EXPLORE §1.5）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// 快照 sidecar 摘要。
    #[serde(default)]
    pub snapshot_digests: Vec<Digest>,
    /// 差分产物摘要。
    #[serde(default)]
    pub deltas: Vec<Digest>,
}

/// 代价：这次实验花了什么。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cost {
    /// GPU 秒。
    pub gpu_sec: u64,
    /// 评测行数。
    pub rows: u64,
}

/// 一条实验记录（EXPLORE §1.5 的形状）。
///
/// `hypothesis` / `protocol` / `arms` / `evidence` / `why` / `cost` / `created`
/// / `engine_version` 是设计权威里定死的字段；
/// `step` / `primitives` / `request` 是为了让轨迹**可回放**而加的扩展
/// （EXPLORE §1.4 要求「每一步必须落盘：选了哪个点、为什么、结果」）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentRecord {
    /// 实验 id（`exp-0001` 这样）。
    pub id: String,
    /// 假设点（因子名 → 取值）。
    pub hypothesis: HypothesisPoint,
    /// 协议版本。
    pub protocol: String,
    /// 实验臂。
    #[serde(default)]
    pub arms: Vec<String>,
    /// 证据。
    pub evidence: Evidence,
    /// 为什么选它（人话）。
    pub why: String,
    /// 代价。
    pub cost: Cost,
    /// 创建时间（ISO 8601 字符串）。
    pub created: String,
    /// 引擎版本。
    pub engine_version: String,
    /// 第几步（回放用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    /// 原语组合（回放用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primitives: Option<Vec<Primitive>>,
    /// 发给 worker 的请求（回放用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<JsonValue>,
}

impl ExperimentRecord {
    /// 造一条记录。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        hypothesis: HypothesisPoint,
        arms: Vec<String>,
        evidence: Evidence,
        why: impl Into<String>,
        cost: Cost,
        created: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            hypothesis,
            protocol: SCHEMA_PROTOCOL.to_string(),
            arms,
            evidence,
            why: why.into(),
            cost,
            created: created.into(),
            engine_version: ENGINE_VERSION.to_string(),
            step: None,
            primitives: None,
            request: None,
        }
    }
}
