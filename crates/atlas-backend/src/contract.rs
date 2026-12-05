//! 四个后端产物的类型与字段语义。
//!
//! 跨字段校验在 [`crate::validate`]：`ok` 必须有值有单位，非 `ok` 必须有原因，
//! identity 必须与请求一致。这里只定义 wire 上的形状与开放词表。

use std::collections::BTreeMap;

use atlas_core::{open_enum, OpenName, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SCHEMA_BACKEND_RESULT;

fn default_exec() -> OpenName {
    OpenName::new("exec")
}

/// Shared component protocol metadata carried by backend artifacts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComponentProtocol {
    /// Logical routing channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
    /// Operation implemented or requested on the channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    /// Input port schema identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<String>,
    /// Output port schema identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<String>,
    /// Evidence receipt, retained as open JSON for cross-language adapters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_receipt: Option<Value>,
    /// Canonical request payload digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_digest: Option<String>,
    /// Canonical result payload digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_digest: Option<String>,
    /// Unique execution attempt identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<String>,
    /// Observed resource facts.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub resource_metadata: Map<String, Value>,
}

impl ComponentProtocol {
    /// SHA-256 digest of canonical serde JSON for a payload.
    pub fn digest<T: Serialize>(payload: &T) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(payload).expect("protocol payload is serializable");
        format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
    }
}

open_enum! {
    /// 一条后端结果处于什么状态。
    pub enum BackendStatus {
        /// 算出了真实值。
        Ok => "ok",
        /// 后端认识这个量，但该模型 / 语料没有提供它。
        Missing => "missing",
        /// Atlas 或后端当前没有计算它所需的能力。
        NeedsBackend => "needs_backend",
        /// 执行失败（起不来、超时、输出不合契约……）。
        Error => "error",
        /// 值算出来了，但缺少参照 / 口径，不能下结论（不是 missing）。
        Undetermined => "undetermined",
    }
}

impl BackendStatus {
    /// 是否是成功结果。
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }
}

// ---------------------------------------------------------------------------
// Manifest：一个后端能算什么
// ---------------------------------------------------------------------------

/// transport 声明。`kind` 开放；当前运行时只实现 `exec`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransportDecl {
    /// 传输种类；开放词表（`exec` / `http` / `hf-transformers` / 任意）。
    #[serde(default = "default_exec")]
    pub kind: OpenName,
    /// 命令 argv（`command[0]` 是程序，其余是参数）。只有 `exec` 消费它。
    #[serde(default)]
    pub command: Vec<String>,
    /// `internal` 传输的处理器名（Atlas 进程内已注册的算术）。
    /// 其他 transport 可忽略；`internal` 必须给出非空名字。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler: Option<String>,
    /// 追加到子进程环境变量里的键值。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// 子进程工作目录；未提供则继承调用方。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// 单次调用超时（毫秒）；未提供表示不设超时，由调用方决定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Default for TransportDecl {
    fn default() -> Self {
        Self {
            kind: default_exec(),
            command: Vec::new(),
            handler: None,
            env: BTreeMap::new(),
            cwd: None,
            timeout_ms: None,
            meta: Map::new(),
        }
    }
}

/// 模型选择器：每个非空字段都必须匹配；全空 = 不限。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSelector {
    /// 模型 id 精确匹配。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 模型格式精确匹配（`safetensors` / `gguf` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 模型 uri 前缀匹配。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri_prefix: Option<String>,
    /// 模型 `meta` 的键值子集匹配。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, Value>,
}

impl ModelSelector {
    /// 选择器是否不限制任何字段。
    pub fn is_wildcard(&self) -> bool {
        self.id.is_none()
            && self.format.is_none()
            && self.uri_prefix.is_none()
            && self.meta.is_empty()
    }

    /// 人读描述（用于缺失原因）。
    pub fn describe(&self) -> String {
        if self.is_wildcard() {
            return "*".to_string();
        }
        let mut parts = Vec::new();
        if let Some(id) = &self.id {
            parts.push(format!("id={id}"));
        }
        if let Some(format) = &self.format {
            parts.push(format!("format={format}"));
        }
        if let Some(prefix) = &self.uri_prefix {
            parts.push(format!("uri_prefix={prefix}"));
        }
        for (key, value) in &self.meta {
            parts.push(format!("meta.{key}={value}"));
        }
        parts.join(" & ")
    }
}

/// 语料选择器：每个非空字段都必须匹配；全空 = 不限。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorpusSelector {
    /// 语料 id 精确匹配。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 语料格式精确匹配（`text_utf8` / `jsonl` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 语言精确匹配。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// 语料 uri 前缀匹配。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri_prefix: Option<String>,
    /// 语料 `meta` 的键值子集匹配。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, Value>,
}

impl CorpusSelector {
    /// 选择器是否不限制任何字段。
    pub fn is_wildcard(&self) -> bool {
        self.id.is_none()
            && self.format.is_none()
            && self.language.is_none()
            && self.uri_prefix.is_none()
            && self.meta.is_empty()
    }

    /// 人读描述（用于缺失原因）。
    pub fn describe(&self) -> String {
        if self.is_wildcard() {
            return "*".to_string();
        }
        let mut parts = Vec::new();
        if let Some(id) = &self.id {
            parts.push(format!("id={id}"));
        }
        if let Some(format) = &self.format {
            parts.push(format!("format={format}"));
        }
        if let Some(language) = &self.language {
            parts.push(format!("language={language}"));
        }
        if let Some(prefix) = &self.uri_prefix {
            parts.push(format!("uri_prefix={prefix}"));
        }
        for (key, value) in &self.meta {
            parts.push(format!("meta.{key}={value}"));
        }
        parts.join(" & ")
    }
}

/// 一条可计算能力。
///
/// 语义：
/// - `pathways` 为空 = 不限通路；非空 = 请求的 pathway 必须精确命中一条；
/// - `units` 为空 = 不限制输出单位；非空 = 请求指定单位时必须是其中之一；
/// - `models` / `corpora` 为空 = 继承 manifest 级选择器；非空 = 覆盖它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendCapability {
    /// Shared component protocol profile for this capability.
    #[serde(default)]
    pub protocol: ComponentProtocol,

    /// 该能力计算的量名（开放词表），与通路、单位一起界定这条后端能力的覆盖范围。
    pub quantity: String,
    /// 能计算该量的通路；空 = 不限。
    #[serde(default)]
    pub pathways: Vec<String>,
    /// 能返回的单位；空 = 不限制。
    #[serde(default)]
    pub units: Vec<Unit>,
    /// 请求 `params` 里必须出现的键。
    #[serde(default)]
    pub required_parameters: Vec<String>,
    /// 该能力限定的模型；非空时覆盖 manifest 级选择器。
    #[serde(default)]
    pub models: Vec<ModelSelector>,
    /// 该能力限定的语料；非空时覆盖 manifest 级选择器。
    #[serde(default)]
    pub corpora: Vec<CorpusSelector>,
    /// 自由补充（估计器、精度、设备……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.backend/1`：一个后端的完整声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendManifest {
    /// Shared component protocol profile.
    #[serde(default)]
    pub protocol: ComponentProtocol,
    /// schema 标识（必须是 `atlas.backend/1`）。
    pub schema: String,
    /// 后端 id；全局唯一，用作注册文件名。
    pub id: String,
    /// 后端种类；开放词表（`python` / `hf` / `rust` / `remote` / 任意）。
    pub kind: OpenName,
    /// 是否可用；未声明 = 未知，不当作可用也不当作不可用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available: Option<bool>,
    /// 传输与调用方式。
    #[serde(default)]
    pub transport: TransportDecl,
    /// 能计算的量。
    #[serde(default)]
    pub capabilities: Vec<BackendCapability>,
    /// 默认接受的模型；空 = 不限。
    #[serde(default)]
    pub models: Vec<ModelSelector>,
    /// 默认接受的语料；空 = 不限。
    #[serde(default)]
    pub corpora: Vec<CorpusSelector>,
    /// 资源 / 规模限制（开放字段，由调用方解释）。
    #[serde(default)]
    pub limits: Map<String, Value>,
    /// 谁声明、依据什么、何时生成（开放字段）。
    #[serde(default)]
    pub provenance: Map<String, Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

// ---------------------------------------------------------------------------
// Request：要算什么
// ---------------------------------------------------------------------------

/// 请求里的模型身份。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelRef {
    /// 模型 id（调用方定义的稳定名字）。
    pub id: String,
    /// 模型 uri（本地路径 / hub 地址 / 任意定位符）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// 模型格式（`safetensors` / `gguf` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 自由补充（dtype、revision、量化口径……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 请求里的语料身份。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorpusRef {
    /// 语料 id。
    pub id: String,
    /// 语料 uri（文件 / 目录 / 行集库 / 任意定位符）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// 语料格式（`text_utf8` / `jsonl` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 语料语言。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// 自由补充（截断长度、行集口径、模板……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 请求的溯源：谁、为什么。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RequestProvenance {
    /// 谁发起的（人 / 脚本 / 上游组件）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub requested_by: String,
    /// 为什么需要这个测量。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl BackendRequest {
    /// 结果的 identity 应当回显的字段。
    pub fn identity(&self) -> RequestIdentity {
        RequestIdentity {
            backend: self.backend.clone(),
            quantity: self.quantity.clone(),
            pathway: self.pathway.clone(),
            model: self.model.id.clone(),
            corpus: self.corpus.as_ref().map(|corpus| corpus.id.clone()),
        }
    }
}

/// `atlas.backend_request/1`：一条要外部后端计算的测量请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendRequest {
    /// Shared component protocol profile.
    #[serde(default)]
    pub protocol: ComponentProtocol,
    /// schema 标识（必须是 `atlas.backend_request/1`）。
    pub schema: String,
    /// 目标后端 id；空 = 让 Atlas 在所有后端里解析选择。
    #[serde(default)]
    pub backend: String,
    /// 要计算的量名；开放词表。
    pub quantity: String,
    /// 通路；空 = 模型级 / 与通路无关。
    #[serde(default)]
    pub pathway: String,
    /// 模型身份。
    pub model: ModelRef,
    /// 语料身份；模型级量可以没有。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<CorpusRef>,
    /// 期望单位；未提供 = 由后端选择并在结果里报告。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 随机种子（可复现要求）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 步数 / 迭代预算（由后端解释）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    /// 后端特有的参数；开放字段。
    #[serde(default)]
    pub params: Map<String, Value>,
    /// 请求溯源。
    #[serde(default)]
    pub provenance: RequestProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

// ---------------------------------------------------------------------------
// Result：算出了什么
// ---------------------------------------------------------------------------

/// 结果回显的请求身份；必须与请求逐字段一致。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RequestIdentity {
    /// 目标后端 id。
    pub backend: String,
    /// 量名。
    pub quantity: String,
    /// 通路。
    #[serde(default)]
    pub pathway: String,
    /// 模型 id。
    pub model: String,
    /// 语料 id；模型级量为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
}

/// 结果溯源：Atlas 在调用后补齐实际观测值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResultProvenance {
    /// 实际执行的后端 id。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend: String,
    /// 后端种类。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend_kind: String,
    /// 传输种类。
    #[serde(default = "default_exec")]
    pub transport: OpenName,
    /// 实际执行的 argv。
    #[serde(default)]
    pub command: Vec<String>,
    /// 子进程退出码；未执行 / 被信号终止为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// 实际耗时（毫秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// stderr 尾部（截断后）；空表示没有输出。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stderr_tail: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Default for ResultProvenance {
    fn default() -> Self {
        Self {
            backend: String::new(),
            backend_kind: String::new(),
            transport: default_exec(),
            command: Vec::new(),
            exit_code: None,
            elapsed_ms: None,
            stderr_tail: String::new(),
            meta: Map::new(),
        }
    }
}

/// `atlas.backend_result/1`：一条真实测量结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendResult {
    /// Shared component protocol profile.
    #[serde(default)]
    pub protocol: ComponentProtocol,
    /// schema 标识（必须是 `atlas.backend_result/1`）。
    pub schema: String,
    /// 回显的请求身份。
    pub identity: RequestIdentity,
    /// 状态。
    pub status: BackendStatus,
    /// 真实值；任意 JSON（标量 / 数组 / 对象）。只有 `ok` 允许出现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 值的单位。`ok` 必须给出（开放词表，未知单位也接受）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 非 `ok` 的原因；`ok` 必须为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 执行溯源。
    #[serde(default)]
    pub provenance: ResultProvenance,
    /// 自由补充（n、seed、采样口径、匹配 null……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl BackendResult {
    /// 由请求构造一条合成结果（无值），用于 `needs_backend` / `error`。
    pub fn synthesized(
        request: &BackendRequest,
        status: BackendStatus,
        reason: impl Into<String>,
        provenance: ResultProvenance,
    ) -> Self {
        Self {
            protocol: ComponentProtocol::default(),
            schema: SCHEMA_BACKEND_RESULT.to_string(),
            identity: request.identity(),
            status,
            value: None,
            unit: None,
            reason: Some(reason.into()),
            provenance,
            meta: Map::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Selection：哪些后端能接
// ---------------------------------------------------------------------------

/// 一条匹配：某个后端的一条 capability 能接这条请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendMatch {
    /// 后端 id。
    pub backend: String,
    /// 后端种类。
    pub kind: OpenName,
    /// 传输种类。
    pub transport: OpenName,
    /// 命中的量名。
    pub quantity: String,
    /// 命中的通路。
    pub pathway: String,
    /// 后端声明的可返回单位。
    pub units: Vec<Unit>,
    /// 后端要求的请求参数。
    #[serde(default)]
    pub required_parameters: Vec<String>,
    /// 后端声明的可用性。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available: Option<bool>,
    /// manifest 来源（文件路径 / `<memory>`）。
    pub source: String,
}

/// 一个不能接这条请求的后端及原因。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendMiss {
    /// 后端 id。
    pub backend: String,
    /// 为什么不能接。
    pub reason: String,
}

/// `atlas.backend_selection/1`：解析结果（能接的 + 不能接的与原因）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendSelection {
    /// schema 标识（必须是 `atlas.backend_selection/1`）。
    pub schema: String,
    /// 请求身份。
    pub identity: RequestIdentity,
    /// 是否至少有一个后端能接。
    pub ok: bool,
    /// 能接的后端（按 manifest 顺序）。
    pub matches: Vec<BackendMatch>,
    /// 不能接的后端及原因（请求显式指定 backend 时只报那一个）。
    pub misses: Vec<BackendMiss>,
}

impl BackendSelection {
    /// 在全部匹配里选一条来执行（`run` 用）。
    ///
    /// 排序只看可核对的事实，与后端名无关：
    /// 1. 显式 `available=true` 优先于未声明；
    /// 2. 请求指定的单位被支持优先；
    /// 3. 声明了单位的优先于单位开放的；
    /// 4. 最后按 backend id / source 字典序，保证同样输入得到同样选择。
    pub fn best_match(&self, request: &BackendRequest) -> Option<&BackendMatch> {
        self.matches.iter().min_by(|left, right| {
            score(left, request)
                .cmp(&score(right, request))
                .then_with(|| left.backend.cmp(&right.backend))
                .then_with(|| left.source.cmp(&right.source))
        })
    }
}

fn score(item: &BackendMatch, request: &BackendRequest) -> (u8, u8, u8) {
    let available = match item.available {
        Some(true) => 0,
        None => 1,
        Some(false) => 2,
    };
    let unit_exact = match &request.unit {
        Some(want) if item.units.iter().any(|unit| unit == want) => 0,
        Some(_) => 2,
        None => 1,
    };
    let units_declared = if item.units.is_empty() { 1 } else { 0 };
    (available, unit_exact, units_declared)
}
