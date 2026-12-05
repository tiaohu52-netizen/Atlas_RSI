//! schema id 常量与 JSON Schema 生成。

use serde_json::Value;

use crate::bundle::{BundleMeta, BundleSidecar};
use crate::manifest::ModelManifest;
use crate::normalized::{NormalizedDefinitions, NormalizeRequest};
use crate::protocol::ProtocolMessage;
use crate::scene::SceneSpec;
use crate::snapshot::SnapshotManifest;

// ---------------------------------------------------------------------------
// 版本常量（PROTOCOL §5：改类型必须改它）
// ---------------------------------------------------------------------------

/// bundle 的格式版本。PROTOCOL §1.2 的示例里写的就是 `atlas.bundle/2`。
pub const SCHEMA_BUNDLE: &str = "atlas.bundle/2";

/// 快照清单的格式版本。清单里的 bundles 是 `{key: digest}` 映射（PROTOCOL §2），
/// 与旧格式（存文件名 / 存 key 列表）不兼容，所以是 2。
pub const SCHEMA_SNAPSHOT: &str = "atlas.snapshot/2";

/// 场景规格的格式版本。场景格式这次没变，与 Python 侧 `atlas.scene/1` 一致。
pub const SCHEMA_SCENE: &str = "atlas.scene/1";

/// 落盘 sidecar 的格式版本。
///
/// 为什么要单独一个版本号：wire 上的 bundle（`atlas.bundle/2`）把值**内联**成
/// base64，而落盘的 sidecar 只记 `value.digest`（值单独存成 blob，PROTOCOL §2）。
/// 形状不同就必须各有一个契约 id —— 否则会出现「盖着 bundle/2 的名却写 sidecar 的形状」，
/// 闸门按 bundle/2 校验必然判死，而产物本身是好的。
pub const SCHEMA_BUNDLE_SIDECAR: &str = "atlas.bundle_sidecar/1";

/// 协议自身的版本（PROTOCOL §5：PROTOCOL.md 的版本 = SCHEMA_PROTOCOL）。
pub const SCHEMA_PROTOCOL: &str = "atlas.protocol/1";

/// 模型清单的版本常量由清单类型自己拥有（`manifest.rs`）：清单**不是**声明，
/// 以前它写 `atlas.declaration/1` / `/2` —— 那两个 id 属于自测量声明，
/// 在 legacy 识别路径下不做字段级校验。
pub use crate::manifest::SCHEMA_MODEL_MANIFEST;

/// atlas-core 自己拥有的 schema kind（协议产物 + 定义身份产物）。
///
/// 这只是**全量注册表**的一个分片；`atlas-registry` 把它们与训练侧、
/// 自测量、账本、模型空间的 kind 合并成唯一入口。
pub const SCHEMA_KINDS: [&str; 11] = [
    "bundle",
    "bundle_sidecar",
    "snapshot",
    "scene",
    "protocol",
    "rows",
    "normalize_request",
    "normalized_definition",
    "model_manifest",
    "cooperative_edit_report",
    "cooperative_patch",
];

/// kind ↔ schema id 对照表；与 [`SCHEMA_KINDS`] 同序。
pub const SCHEMA_IDS: [(&str, &str); 11] = [
    ("bundle", SCHEMA_BUNDLE),
    ("bundle_sidecar", SCHEMA_BUNDLE_SIDECAR),
    ("snapshot", SCHEMA_SNAPSHOT),
    ("scene", SCHEMA_SCENE),
    ("protocol", SCHEMA_PROTOCOL),
    ("rows", crate::rows::SCHEMA_ROWS),
    ("normalize_request", crate::normalized::SCHEMA_NORMALIZE_REQUEST),
    ("normalized_definition", crate::normalized::SCHEMA_NORMALIZED_DEFINITION),
    ("model_manifest", SCHEMA_MODEL_MANIFEST),
    ("cooperative_edit_report", crate::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_REPORT),
    ("cooperative_patch", crate::cooperative_patch::SCHEMA_COOPERATIVE_PATCH),
];

/// 已废弃但仍需识别的 schema id → kind。
///
/// `/1` 与 `/2` **结构不同**，校验时由注册表按版本分派（见
/// `atlas_registry::schema_for_artifact`）；这里只负责识别。
pub const SCHEMA_ALIASES: [(&str, &str); 2] = [
    ("bundle", "atlas.bundle/1"),
    ("snapshot", "atlas.snapshot/1"),
];

/// 由产物里的 `schema` 标识反查 kind；未知标识返回 `None`。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    for (kind, id) in SCHEMA_IDS {
        if id == schema {
            return Some(kind);
        }
    }
    for (kind, id) in SCHEMA_ALIASES {
        if id == schema {
            return Some(kind);
        }
    }
    None
}

/// 生成 schema 时的错误。
#[derive(Debug, thiserror::Error)]
pub enum SchemaError {
    /// 未知产物类型（可用 kind 由 [`SCHEMA_KINDS`] 给出，不在消息里手抄一份名单）。
    #[error("未知 schema 类型 `{0}`（可用 kind 见 atlas schema --list）")]
    UnknownKind(String),
    /// schema 文档序列化失败。
    #[error("schema 序列化失败：{0}")]
    Serialize(#[from] serde_json::Error),
}

/// 生成指定 kind 的 JSON Schema（PROTOCOL §3 第一层闸的入口）。
///
/// **为什么按 kind 分发**：CLI 的 `atlas schema --kind` 要按产物类型导出，
/// 而每种产物对应不同的 Rust 类型；把映射收在这里，
/// 其它 crate 就不必各自知道「哪种产物对应哪个类型」—— schema 的唯一源头是本 crate。
pub fn try_schema_of(kind: &str) -> Result<Value, SchemaError> {
    let root = match kind {
        "bundle" => schemars::schema_for!(BundleMeta),
        "bundle_sidecar" => schemars::schema_for!(BundleSidecar),
        "snapshot" => schemars::schema_for!(SnapshotManifest),
        "scene" => schemars::schema_for!(SceneSpec),
        "protocol" => schemars::schema_for!(ProtocolMessage),
        "rows" => schemars::schema_for!(crate::rows::RowsMeta),
        "normalize_request" => schemars::schema_for!(NormalizeRequest),
        "normalized_definition" => schemars::schema_for!(NormalizedDefinitions),
        "model_manifest" => schemars::schema_for!(ModelManifest),
        "cooperative_edit_report" => schemars::schema_for!(crate::cooperative_edit::CooperativeReport),
        "cooperative_patch" => schemars::schema_for!(crate::cooperative_patch::CooperativePatch),
        other => return Err(SchemaError::UnknownKind(other.to_string())),
    };
    Ok(serde_json::to_value(root)?)
}

/// 生成指定 kind 的 JSON Schema；出错时把错误变成数据。
///
/// 协议 §1 要求「错误是数据」，CLI 也要能把它当 JSON 打印出来而不是崩掉。
pub fn schema_of(kind: &str) -> Value {
    match try_schema_of(kind) {
        Ok(schema) => schema,
        Err(err) => serde_json::json!({
            "error": {
                "type": "SchemaError",
                "message": err.to_string(),
            }
        }),
    }
}
