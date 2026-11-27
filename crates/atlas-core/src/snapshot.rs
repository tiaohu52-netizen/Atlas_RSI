//! 快照清单。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// ---------------------------------------------------------------------------
// §2 存储
// ---------------------------------------------------------------------------

/// 内容寻址摘要（sha256 十六进制串）。
///
/// 做成 newtype 而不是裸 String：摘要和「随便一个字符串」混用时，
/// 编译器能拦住「把 key 写进 digest 的位置」这类低级错。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct Digest(pub String);

/// 快照清单（PROTOCOL §2）。
///
/// 清单里**只存 digest 映射，不存文件名** ⇒ 改名不破引用；
/// 值与 sidecar 分开存，sidecar 里再记 `value.digest`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SnapshotManifest {
    /// 格式版本（`atlas.snapshot/2`）。
    pub schema: String,
    /// 快照 id。
    pub snapshot_id: String,
    /// 创建时间。
    pub created: String,
    /// 模型摘要（自由 JSON）。
    #[serde(default)]
    pub model: Map<String, Value>,
    /// bundle 数量。
    pub n_bundles: u64,
    /// bundle key → 内容摘要。
    pub bundles: BTreeMap<String, Digest>,
}
