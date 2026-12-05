//! 身份、见证与请求的类型。subject 名、产物结构、摘要算法长度都是输入数据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SCHEMA_IDENTITY;

/// 一种摘要算法的**声明**（数据）。
///
/// 完整长度由调用方给出，源码里不保留 `sha256 → 64` 这类表；因此新增一种摘要
/// 算法不需要改 Rust，也永远不会把短摘要误当完整身份。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DigestAlgorithm {
    /// 算法名（`sha256` / 任意）。
    pub name: String,
    /// 完整十六进制长度。
    pub hex_length: u32,
}

/// 一条摘要声明。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DigestDecl {
    /// 摘要文本（可带 `algo:` 前缀）。
    pub value: String,
    /// 算法名；缺省时按前缀推断，推不出即未知。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<String>,
    /// 调用方声明「这是整份内容的摘要」；仍需与算法长度核对才升级为完整强度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
    /// 调用方自报的强度；与本组件的分级冲突时点名并降级，不自上而下放宽。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_strength: Option<String>,
}

/// 一个分片身份（例如 tokenizer 的逐文件摘要）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PartDecl {
    /// 分片名（文件名片段、张量名……数据）。
    pub name: String,
    /// 该分片的摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<DigestDecl>,
}

/// 身份的一侧引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdentityRef {
    /// 从文档里按路径取值（`objects[1].provenance.digest`）；与 `digest` 二选一。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,
    /// 文档内的取值路径；点分段 + 可选 `[索引]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// 直接给出的摘要声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<DigestDecl>,
    /// 分片清单（逐文件比较用）。
    #[serde(default)]
    pub parts: Vec<PartDecl>,
    /// 名字引用（**只用于定位**；同名不证明同一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 对象种类（weights / tokenizer / dataset / script / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// 适用域（哪个 corpus、哪个条件、哪个任务）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 把文档里某个对象映射成 `parts` 的路径（tokenizer 文件表这类结构）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts_from: Option<String>,
    #[serde(default)]
    /// 每个 part 对象里承载摘要的键名，缺省 `digest`；`parts_from` 决定取哪些子对象。
    pub parts_path: Option<String>,
}

/// 一份可核对的产物文档（bundle / computation / comparison / adapter manifest）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactDocument {
    /// 文档 id。
    pub id: String,
    /// 文档内容。
    pub content: Value,
}

/// 一个待解析的 subject 对。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubjectPair {
    /// subject 名（`model.weights` 之类；数据）。
    pub subject: String,
    /// 左侧引用。
    pub left: IdentityRef,
    /// 右侧引用。
    pub right: IdentityRef,
    /// 关于该 subject 的既有见证。
    #[serde(default)]
    pub witnesses: Vec<Witness>,
}

/// 适用维度（缺任何一侧就整体 `undetermined`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DimensionDecl {
    /// 维度名（`corpus` / `condition` / 任意）。
    pub name: String,
    /// 左侧取值；`None` = 缺。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<String>,
    /// 右侧取值；`None` = 缺。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<String>,
}

/// 一条可复算见证。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Witness {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 该见证指向的 subject。
    pub subject: String,
    /// 依据：`computed`（本组件算出）/ `declared`（调用方声明）/ `observed`（实测）。
    pub basis: String,
    /// 见证给出的摘要（若有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<DigestDecl>,
    /// 定位符（文件、URI、产物 id）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<String>,
    /// 见证自身的强度分级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<String>,
    /// 自由补充（命令、版本、设备……）。
    #[serde(default)]
    pub evidence: Map<String, Value>,
}

/// `provenance.resolve` 的请求。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolveRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 解析 id。
    pub id: String,
    /// 摘要算法表（数据）。
    #[serde(default)]
    pub digest_algorithms: Vec<DigestAlgorithm>,
    /// 参与解析的文档。
    #[serde(default)]
    pub documents: Vec<ArtifactDocument>,
    /// 待解析的 subject 对。
    #[serde(default)]
    pub subjects: Vec<SubjectPair>,
    /// 全局见证（按 subject 归入）。
    #[serde(default)]
    pub witnesses: Vec<Witness>,
    /// 适用维度。
    #[serde(default)]
    pub dimensions: Vec<DimensionDecl>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 本组件认定的强度档位。
pub mod strength {
    /// 完整内容摘要（与声明的算法长度一致）。
    pub const FULL: &str = "full_content_digest";
    /// 短摘要或只声明未核对。
    pub const SHORT: &str = "short_or_declared";
    /// 没有摘要。
    pub const MISSING: &str = "missing";
    /// 算法不在声明表里，无法判断是否完整。
    pub const UNKNOWN_ALGORITHM: &str = "unknown_algorithm";
    /// 不是十六进制摘要文本。
    pub const UNPARSABLE: &str = "unparsable";
}

/// 一个身份（`atlas.identity/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Identity {
    /// 契约标识。
    pub schema: String,
    /// subject 名。
    pub subject: String,
    /// 对象种类。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// 摘要文本（原样保留）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 摘要算法。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<String>,
    /// 依据：`computed` / `declared` / `extracted` / `name_only` / `missing`。
    pub basis: String,
    /// 强度档位。
    pub strength: String,
    /// 分片身份。
    #[serde(default)]
    pub parts: Vec<IdentityPart>,
    /// 适用域。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 来源（文档 id + 路径）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// 具名问题（强度降级、路径找不到……）。
    #[serde(default)]
    pub issues: Vec<String>,
}

impl Default for Identity {
    fn default() -> Self {
        Self {
            schema: SCHEMA_IDENTITY.into(),
            subject: String::new(),
            kind: None,
            digest: None,
            algorithm: None,
            basis: "missing".into(),
            strength: strength::MISSING.into(),
            parts: Vec::new(),
            applicability: None,
            source: None,
            issues: Vec::new(),
        }
    }
}

/// 一个分片身份。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdentityPart {
    /// 分片名。
    pub name: String,
    /// 摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 强度档位。
    pub strength: String,
    /// 算法。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<String>,
    /// 具名问题。
    #[serde(default)]
    pub issues: Vec<String>,
}

/// 一条判定。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Verdict {
    /// `same` / `different` / `unknown` / `incomparable`。
    pub status: String,
    /// 依据说明。
    pub reason: String,
    /// 左侧强度。
    pub left_strength: String,
    /// 右侧强度。
    pub right_strength: String,
    /// 用了多少条见证。
    pub witnesses_used: usize,
    /// 缺什么才能升级判定。
    #[serde(default)]
    pub missing: Vec<String>,
}

/// 一个 subject 的解析结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubjectResolution {
    /// subject 名。
    pub subject: String,
    /// 左身份。
    pub left: Identity,
    /// 右身份。
    pub right: Identity,
    /// 判定。
    pub verdict: Verdict,
    /// 参与合并的见证（冲突时全部留下）。
    #[serde(default)]
    pub witnesses: Vec<Witness>,
}

/// `provenance.resolve` 的输出（`atlas.provenance_resolution/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProvenanceResolution {
    /// 契约标识。
    pub schema: String,
    /// 解析 id。
    pub id: String,
    /// 整体状态：`same` / `different` / `unknown` / `incomparable` / `undetermined`。
    pub status: String,
    /// 逐 subject 结果。
    pub subjects: Vec<SubjectResolution>,
    /// 缺失的适用维度。
    pub missing_dimensions: Vec<String>,
    /// 摘要算法表回显（可核对分级依据）。
    pub digest_algorithms: Vec<String>,
    /// 结论边界。
    pub claim_boundary: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `provenance.compare` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompareRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 左侧身份。
    pub left: Identity,
    /// 右侧身份。
    pub right: Identity,
    /// 摘要算法表。
    #[serde(default)]
    pub digest_algorithms: Vec<DigestAlgorithm>,
    /// 相关见证。
    #[serde(default)]
    pub witnesses: Vec<Witness>,
}

/// `provenance.compare` 的输出（`atlas.identity_comparison/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdentityComparison {
    /// 契约标识。
    pub schema: String,
    /// 判定。
    pub verdict: Verdict,
    /// 左侧身份回显。
    pub left: Identity,
    /// 右侧身份回显。
    pub right: Identity,
    /// 分片级逐条判定。
    #[serde(default)]
    pub part_verdicts: Vec<PartVerdict>,
    /// 结论边界。
    pub claim_boundary: String,
}

/// 一条分片判定。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PartVerdict {
    /// 分片名。
    pub name: String,
    /// 判定。
    pub status: String,
    /// 说明。
    pub reason: String,
}

/// `provenance.witness` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 要出见证的 subject。
    pub subject: String,
    /// 摘要算法表。
    #[serde(default)]
    pub digest_algorithms: Vec<DigestAlgorithm>,
    /// 见证来源：文档内容（会被规范化后取摘要）或已声明的摘要。
    #[serde(default)]
    pub sources: Vec<WitnessSource>,
    /// 定位符。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub evidence: Map<String, Value>,
}

/// 一条见证来源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessSource {
    /// 内容（JSON 值）；本组件对它的**规范化文本**取摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    /// 已经是摘要的声明（basis = `declared`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<DigestDecl>,
}
