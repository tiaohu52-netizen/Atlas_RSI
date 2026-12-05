//! worker 请求、响应与协议行。

use std::collections::BTreeMap;
use std::sync::OnceLock;

use schemars::JsonSchema;
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};

use crate::bundle::BundleMeta;
use crate::open::{ProbeKind, WorkerOp};

/// 唯一协议事实源：Rust 类型层与 Python worker 共同消费同一份数据文件。
/// 版本、接口名、通道名、响应变体、共享引用字段、值状态只在那里写一次。
pub const WORKER_PROTOCOL_CONTRACT_JSON: &str =
    include_str!("../../../atlas_runtime/data/worker_protocol.json");

static PROTOCOL_CONTRACT: OnceLock<serde_json::Value> = OnceLock::new();

/// 协议数据（构建期嵌入；解析失败是构建错误，不静默降级）。
pub fn worker_protocol_contract() -> &'static serde_json::Value {
    PROTOCOL_CONTRACT.get_or_init(|| {
        serde_json::from_str(WORKER_PROTOCOL_CONTRACT_JSON)
            .expect("atlas_runtime/data/worker_protocol.json 必须是合法 JSON")
    })
}

fn protocol_str(key: &str) -> &'static str {
    worker_protocol_contract()[key]
        .as_str()
        .unwrap_or_else(|| panic!("worker_protocol.json 缺少字符串字段 {key}"))
}

/// 当前 worker 线格式版本；请求与响应必须一致。
pub fn worker_protocol_version() -> &'static str {
    protocol_str("version")
}

/// 响应行的 interface；CLI 与检查规则也从这里取，不另写一份。
pub fn worker_protocol_interface() -> &'static str {
    protocol_str("interface")
}

/// 通道名（`stdout` / `stream`）；缺省值由数据文件给出。
pub fn worker_protocol_channel(name: &str) -> &'static str {
    worker_protocol_contract()["channels"][name]
        .as_str()
        .unwrap_or_else(|| panic!("worker_protocol.json 缺少 channels.{name}"))
}

/// Shared producer-guard and weight-chain format identifiers used by the resident worker.
pub fn worker_protocol_format(name: &str) -> &'static str {
    worker_protocol_contract()["format_tags"][name]
        .as_str()
        .unwrap_or_else(|| panic!("worker_protocol.json 缺少 format_tags.{name}"))
}

/// Shared references carried by every worker stream item.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StreamRefs {
    /// 线格式版本；缺省视为未声明（旧行），由 CLI 决定是否拒绝。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 响应行的 interface 名，与协议数据文件同源，不在此处另写一份。
    pub interface: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 产生这一行的操作类型，取 `op` 的线格式名。
    pub operation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 通道名（`stdout` / `stream`），缺省值由协议数据文件给出。
    pub channel: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// 这一行引用的证据 id 列表；空 = 未引用任何证据。
    pub evidence_refs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 口径块引用；核对观测条件时按它取上游口径。
    pub caliber_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 出处块引用；按它取上游字节与摘要。
    pub provenance_ref: Option<String>,
}

// ---------------------------------------------------------------------------
// §1.1 请求
// ---------------------------------------------------------------------------

// `WorkerOp` / `ProbeKind` 同样是开放词表，见 `open.rs`。

/// Rust → worker 的请求（PROTOCOL §1.1）。
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
pub struct WorkerRequest {
    /// 线格式版本；`None` = 调用方未声明（CLI 不强制）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// 操作类型。
    pub op: WorkerOp,
    /// 探针名：**`op == "probe"` 时必填**。
    ///
    /// 「op 与 probe 的联动」是跨字段规则，schema 表达不了，
    /// 属于 atlas-check 第二层（语义 lint）的负例，不在这里硬编。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeKind>,
    /// 模型 spec（由适配器层解析；协议不约束它的内部形状）。
    pub model: String,
    /// 挂载物（LoRA step / 4bit 底座等）；`None` 或空串 = 不挂。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// 行 id 列表；空 = 用行集前 N 行。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<String>>,
    /// 每行前多少 token。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<u64>,
    /// 行集名（会写进 bundle 的 caliber）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rowset: Option<String>,
    /// 观测计划路径：**`op == "observe"` 时必填**。
    ///
    /// 与 `probe` 同理，「op 与 plan 的联动」是跨字段规则，由 `atlas-check`
    /// 的语义 lint 层守住，不在协议结构里硬编。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    /// 开放扩展字段；未知的探针参数和干预声明必须原样保留。
    #[serde(default, flatten)]
    pub extensions: serde_json::Map<String, serde_json::Value>,
}

impl Serialize for WorkerRequest {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        const RESERVED: &[&str] = &[
            "version", "op", "probe", "model", "adapter", "rows", "cut", "rowset", "plan",
        ];
        if let Some(key) = self.extensions.keys().find(|key| RESERVED.contains(&key.as_str())) {
            return Err(serde::ser::Error::custom(format!(
                "worker request extension conflicts with protocol field `{key}`"
            )));
        }
        let mut map = serializer.serialize_map(None)?;
        if let Some(value) = &self.version { map.serialize_entry("version", value)?; }
        map.serialize_entry("op", &self.op)?;
        if let Some(value) = &self.probe { map.serialize_entry("probe", value)?; }
        map.serialize_entry("model", &self.model)?;
        if let Some(value) = &self.adapter { map.serialize_entry("adapter", value)?; }
        if let Some(value) = &self.rows { map.serialize_entry("rows", value)?; }
        if let Some(value) = &self.cut { map.serialize_entry("cut", value)?; }
        if let Some(value) = &self.rowset { map.serialize_entry("rowset", value)?; }
        if let Some(value) = &self.plan { map.serialize_entry("plan", value)?; }
        for (key, value) in &self.extensions { map.serialize_entry(key, value)?; }
        map.end()
    }
}

impl WorkerRequest {
    /// 挂载物：空串按「不挂」处理（协议里 adapter 为空串即不挂）。
    pub fn adapter_spec(&self) -> Option<&str> {
        self.adapter.as_deref().filter(|s| !s.is_empty())
    }
}

// ---------------------------------------------------------------------------
// §1.2 响应
// ---------------------------------------------------------------------------

/// worker → Rust 的响应（PROTOCOL §1.2）：bundle / done / error 三选一。
///
/// 用 externally tagged enum，是因为协议要求响应行**恰好**是
/// `{"bundle": {...}}` / `{"done": {...}}` / `{"error": {...}}` 三种形状之一。
impl WorkerResponse {
    /// 这条响应携带的流引用；`bundle` 行没有引用槽（数据本身不是流控制行）。
    pub fn stream_refs(&self) -> Option<&StreamRefs> {
        match self {
            Self::Bundle(_) => None,
            Self::Done(done) => Some(&done.refs),
            Self::Error(error) => Some(&error.refs),
            Self::Observe(event) => Some(&event.refs),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// worker → Rust 的响应行：bundle / done / error / observe 四选一，线形状由 externally tagged 枚举固定。
pub enum WorkerResponse {
    /// 一个数据 bundle。
    ///
    /// **用 newtype 变体而不是 struct 变体**：externally tagged 的 newtype 变体
    /// 线上就是 `{"bundle": {<BundleMeta 的字段>}}`（字段**不**再包一层）。
    /// 若写成 struct 变体 `Bundle { bundle: BundleMeta }`，线上会变成
    /// `{"bundle": {"bundle": {...}}}` —— 多一层，worker 与协议都对不上。
    #[serde(rename = "bundle")]
    Bundle(Box<BundleMeta>),
    /// 跑完了。线上：`{"done": {"n_rows": 32, ...}}`。
    #[serde(rename = "done")]
    Done(DoneInfo),
    /// 出错了 —— **错误是数据**（不许吞异常、不许回空数组）。
    ///
    /// 线上：`{"error": {"type": "ValueError", "message": "...", "where": "...", "hint": "..."}}`。
    #[serde(rename = "error")]
    Error(ErrorInfo),
    /// 一条观测事件。线上：`{"observe": {"node": "...", ...}}`。
    ///
    /// 观测不塞进 bundle：bundle 的值只能是数值数组，而观测事件要带状态、
    /// 窗口、采样数、状态版本与旁路 sink 种类。把它硬塞进数值 bundle 会丢字段，
    /// 所以协议为它单开一种**同样是数据**的行（与 `error` 同级，不是异常）。
    #[serde(rename = "observe")]
    Observe(ObserveEvent),
}

/// 一条观测事件（`atlas.observation_plan/1` 的执行输出行）。
///
/// 与 `atlas.observation/1` 的记录的区别：这是**逐行流**，允许 `progress`
/// 处于 `running` / `pending`；聚合与整体状态由 Rust 侧 `atlas observe record`
/// 负责，worker 不代替控制面下结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObserveEvent {
    /// 节点 id（对应观测计划的 `nodes[].id`）。
    pub node: String,
    /// 端口名；空 = 该节点唯一端口。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub port: String,
    /// 状态；缺省视为 `ok`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// 值；只有 `ok` 允许出现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<serde_json::Value>,
    /// 单位；`ok` 且带值时必须给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 参与聚合的样本数。
    ///
    /// 线上允许 `null` / 缺省（生产方不知道 numel 时如实不给）；进
    /// `atlas.observation/1` 记录时按该契约的声明映射为 0（「0 = 未声明」）。
    /// R12 修复：此前 `u64` 把 `null` 判成反序列化失败，整行被 pump 判 broken。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_count: Option<u64>,
    /// 窗口起点。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_start: Option<u64>,
    /// 窗口终点。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_end: Option<u64>,
    /// 读到的状态版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_version: Option<u64>,
    /// 推进状态（`done` / `pending` / `running` / `dropped`）；缺省 `done`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<String>,
    /// 非 `ok` 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(flatten)]
    /// 这一行共享的流引用：版本、接口、操作、通道、证据、口径与出处。
    pub refs: StreamRefs,
}

/// 收尾统计（PROTOCOL §1.2 的 `done`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DoneInfo {
    /// Optional method output. The worker transport preserves its payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<serde_json::Value>,
    /// 收尾状态：这次收尾是「测到读数」还是「没测出来」。
    ///
    /// 词表在 worker_protocol.json（tables.done_statuses），Rust 不再抄一份；
    /// 缺省 = 未声明（旧回执），由消费方按旧行为处理，
    /// 不许把「没测出来」猜成「测好了」。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// 处理成功的行数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_rows: Option<u64>,
    /// 跳过的行数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_skipped: Option<u64>,
    /// 出错的行数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_errors: Option<u64>,
    /// 耗时（秒）。尽力上报，缺了不该让整条流失败。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_sec: Option<f64>,
    /// 峰值显存（GiB）。同样尽力上报。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_alloc_gib: Option<f64>,
    // —— R12：执行收据字段进契约 ——
    //
    // Python 的 `worker_receipts.ExecutionCost.receipt()` 一直写这些字段，
    // 旧 `DoneInfo` 没有对应槽位，serde 静默丢弃——执行成本证据在 Rust 侧
    // 只剩透传文本。现在它们有类型化槽位，可被消费（RSI 的「最小加载计算」
    // 需要的 n_forward / ir_digest 正是这里）。
    /// 真实前向次数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_forward: Option<u64>,
    /// 按类别的命中计数（如缓存命中）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hits: Option<BTreeMap<String, i64>>,
    /// 种子（生产方声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// 设备。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// 计算 dtype。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// 模型权重摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_digest: Option<String>,
    /// 峰值内存（字节）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_bytes: Option<u64>,
    /// IR 文档摘要表（文档 → {path, digest, bytes}）；形状由生产方声明，原样保留。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_digest: Option<serde_json::Value>,
    /// 缺失的 IR 文档。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_missing: Option<serde_json::Value>,
    #[serde(flatten)]
    /// 这一行共享的流引用：版本、接口、操作、通道、证据、口径与出处。
    pub refs: StreamRefs,
}

/// 错误信息（PROTOCOL §1.2）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorInfo {
    /// 异常类型名（如 `ValueError`）。
    #[serde(rename = "type")]
    pub error_type: String,
    /// 错误信息。
    pub message: String,
    /// 出错位置（如 `probe inner / row 12`）。协议里的键名是 `where`。
    #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// 修法提示。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(flatten)]
    /// 这一行共享的流引用：版本、接口、操作、通道、证据、口径与出处。
    pub refs: StreamRefs,
}

/// 协议的一行：请求或响应。
///
/// NDJSON 逐行一条 JSON，所以「协议行」必须能被唯一归类；
/// 用 untagged 是因为请求与响应的字段集不相交（请求有 `op`，响应有 `bundle`/`done`/`error`），
/// 不需要额外的判别字段。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ProtocolMessage {
    /// 响应行。
    Response(WorkerResponse),
    /// 请求行。
    Request(WorkerRequest),
}
