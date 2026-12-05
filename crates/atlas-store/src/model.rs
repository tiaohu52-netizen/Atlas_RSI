//! 存储层的数据模型与公共常量。


use serde::{Deserialize, Serialize};

use atlas_core::DType;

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

/// 落盘 sidecar 的值引用与 sidecar 本身住在 atlas-core（PROTOCOL §1.2 / §2）。
///
/// **为什么在这里转发而不是另立一份**：落盘 sidecar 与 wire bundle 形状不同
/// （sidecar 只带 `value.digest`，wire 的 `atlas.bundle/2` 把值内联成 base64），
/// 形状不同就必须各有一个契约 id —— 契约的**唯一**声明处是 atlas-core 的类型，
/// 存储层只消费它。两份定义 = 两个契约来源。
pub use atlas_core::{BundleSidecar, SidecarMeta, StoredValueRef};

/// 一次 put_bundle 的结果：值与 sidecar 各自在库里的位置。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleRef {
    /// sidecar blob 的摘要。
    pub sidecar: Digest,
    /// 值 blob 的摘要。
    pub value: Digest,
}
