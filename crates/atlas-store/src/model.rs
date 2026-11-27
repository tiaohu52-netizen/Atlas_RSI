//! 存储层的数据模型与公共常量。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use atlas_core::{Axis, BundleKind, BundleMeta, Caliber, DType, Provenance, Unit};

/// 内容寻址摘要：直接复用 atlas-core 的 newtype，避免同一个摘要出现两种表示。
pub use atlas_core::Digest;

/// v1 快照清单的 schema 值（PROTOCOL §2：schema 字段决定迁移路径）。
pub const SCHEMA_SNAPSHOT_V1: &str = "atlas.snapshot/1";
/// v2 快照清单的 schema 值：与 atlas-core 同源，不另立一个数。
pub use atlas_core::SCHEMA_SNAPSHOT as SCHEMA_SNAPSHOT_V2;

/// 存储层错误。
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// 文件系统错误。
    #[error("文件系统错误：{0}")]
    Io(#[from] std::io::Error),
    /// JSON 编解码错误。
    #[error("JSON 错误：{0}")]
    Json(#[from] serde_json::Error),
    /// digest 非法：必须是 64 位小写 hex。
    #[error("digest 非法（需 64 位小写 hex）：{0}")]
    InvalidDigest(String),
    /// 清单缺少必需字段。
    #[error("清单缺少必需字段：{0}")]
    MissingField(&'static str),
    /// 字段类型或取值不对。
    #[error("字段不合法：{0}")]
    InvalidField(String),
    /// 对象或快照不存在。
    #[error("不存在：{0}")]
    NotFound(String),
    /// 不支持的 schema 版本。
    #[error("不支持的 schema：{0}")]
    UnsupportedSchema(String),
    /// 迁移失败。
    #[error("迁移失败：{0}")]
    Migration(String),
}

/// 本 crate 的统一返回类型。
pub type Result<T> = std::result::Result<T, StoreError>;

/// 从字符串构造 digest。
///
/// 为什么给个构造函数：atlas-core 的 `Digest` 是 newtype，构造点散在各处很容易漏掉校验。
pub fn digest_of(s: impl Into<String>) -> Digest {
    Digest(s.into())
}

/// bundle 的值载荷：dtype + 形状 + 原始 little-endian 字节。
///
/// 为什么这里放原始字节而不是 base64：`data_base64` 是 wire 上的传输形态，
/// 落盘要的是原始字节；解 base64 属于「读产物」，不该进契约 crate。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValuePayload {
    /// 数值类型。
    pub dtype: DType,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 原始 little-endian 字节。
    pub data: Vec<u8>,
}

/// 值引用：sidecar 里对值 blob 的引用（PROTOCOL §2 的 `value.digest`）。
///
/// 为什么不直接用 atlas-core 的 `ValueRef`：它的 `data_base64` 是「值就在 bundle 里」的形态，
/// 而 sidecar 里不能带字节，只能带摘要。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredValueRef {
    /// 数值类型：解读字节时按它决定宽度。
    pub dtype: DType,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 值 blob 的摘要。
    pub digest: Digest,
}

/// sidecar 的元信息部分：与 atlas-core 的 `BundleMeta` 同形，但**不含值**。
///
/// 为什么不是直接用 `BundleMeta`：它的 `value` 字段是内联 base64 的传输形态，
/// 与「sidecar 只记摘要」冲突。字段名保持一致，是为了让 sidecar 的 JSON 形状
/// 仍然是 PROTOCOL §1.2 的 bundle 形状 —— 校验器可以按同一套 schema 验它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SidecarMeta {
    /// 格式版本。
    pub schema: String,
    /// 全局唯一且稳定的 key。
    pub key: String,
    /// 形状类别。
    pub kind: BundleKind,
    /// 单位。
    pub unit: Unit,
    /// 轴集合。
    pub axes: BTreeMap<String, Axis>,
    /// 口径。
    pub caliber: Caliber,
    /// 溯源。
    pub provenance: Provenance,
    /// 自由元信息。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl SidecarMeta {
    /// 从 atlas-core 的 bundle 元信息里取出「不含值」的那部分。
    ///
    /// 字段对应关系只在这一处写死：atlas-core 改字段时，改这里一处就行。
    pub fn from_bundle_meta(meta: &BundleMeta) -> Self {
        Self {
            schema: meta.schema.clone(),
            key: meta.key.clone(),
            kind: meta.kind.clone(),
            unit: meta.unit.clone(),
            axes: meta.axes.clone(),
            caliber: meta.caliber.clone(),
            provenance: meta.provenance.clone(),
            meta: meta.meta.clone(),
        }
    }
}

/// sidecar：bundle 的元信息 + 值引用（只有摘要，没有值字节）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleSidecar {
    /// 摊平的 bundle 元信息。
    #[serde(flatten)]
    pub meta: SidecarMeta,
    /// 值引用。
    pub value: StoredValueRef,
}

/// 一次 put_bundle 的结果：值与 sidecar 各自在库里的位置。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleRef {
    /// sidecar blob 的摘要。
    pub sidecar: Digest,
    /// 值 blob 的摘要。
    pub value: Digest,
}
