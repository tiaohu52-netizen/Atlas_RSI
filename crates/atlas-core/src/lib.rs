//! atlas-core —— atlas 引擎的**契约类型**与 **JSON Schema 唯一源头**。
//!
//! 这个 crate 只做一件事：把 `PROTOCOL.md` §1/§2 写成 Rust 类型，
//! 并用 `schemars` 从这些类型生成 JSON Schema。
//!
//! **为什么 schema 必须由类型生成**：PROTOCOL §3 的第一层闸是「契约层：JSON Schema」。
//! 如果 schema 手写，就会出现「类型改了、schema 没改」的漂移 —— 闸门校验的是一个已经不存在的契约。
//! 所以本 crate **不产出任何手写 schema 文件**，`schema_of()` 是唯一出口。
//!
//! **为什么这里不做值解码**：base64 解码、sha256 摘要要靠 atlas-store 那边的依赖
//! （sha2/hex），而本 crate 的依赖被限制在 serde/serde_json/schemars/thiserror。
//! 这里只保证「一个量长什么样」，不保证「它算得对」—— 后者是 atlas-check 三层闸的活。
//!
//! **为什么字段一律不加 `deny_unknown_fields`**：控制面要能读进别人写的产物；
//! worker 多写一个字段不该让整条 NDJSON 流断掉。严格性放在 atlas-check 的语义层做。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bundle;
mod protocol;
mod scene;
mod schema;
mod snapshot;

pub mod cooperative_edit;
pub mod cooperative_patch;
pub mod definition;
pub mod dynamics;
pub mod identity;
pub mod legacy;
pub mod manifest;
pub mod normalized;
pub mod open;
pub mod rows;
pub mod tensor;

pub use bundle::{
    Axis, Bundle, BundleMeta, BundleSidecar, Caliber, Provenance, SidecarMeta, StoredValueRef,
    ValueRef,
};
pub use definition::{
    canonical_json, compare_definition, declared_equivalences, digest_from_str, digest_of,
    estimator_admission, Admission, Comparability, DeclaredEquivalence, DefinitionIdentity,
    IdentityStrength, AGGREGATION_DEFINITION_KEY, AGGREGATION_DIGEST_KEY, EQUIVALENCES_KEY,
    ESTIMATOR_DEFINITION_KEY, ESTIMATOR_DIGEST_KEY,
};
pub use manifest::{ManifestLayer, ManifestStructure, ModelManifest, SCHEMA_MODEL_MANIFEST};
pub use normalized::{
    NormalizedDefinition, NormalizedDefinitions, NormalizeRequest, NORMALIZE_FORMAT,
    SCHEMA_NORMALIZED_DEFINITION, SCHEMA_NORMALIZE_REQUEST,
};
pub use open::{BundleKind, DType, OpenName, ProbeKind, Scope, Unit, WorkerOp};
pub use protocol::{
    worker_protocol_channel, worker_protocol_contract, worker_protocol_format, worker_protocol_interface,
    worker_protocol_version, DoneInfo, ErrorInfo, ObserveEvent, ProtocolMessage, StreamRefs,
    WorkerRequest, WorkerResponse, WORKER_PROTOCOL_CONTRACT_JSON,
};
pub use rows::{RowStats, RowsMeta, SCHEMA_ROWS};
pub use scene::{
    Camera, Card, CardNumber, CardSeries, Depth, Edge, Field, FieldAxis, FieldKind, Instance,
    ModelSpec, SceneSpec, SeriesPoint, SourceRef, Style, Timeline, Transform, Vec3, View,
};
pub use schema::{
    kind_of_schema, schema_of, try_schema_of, SchemaError, SCHEMA_ALIASES, SCHEMA_BUNDLE,
    SCHEMA_BUNDLE_SIDECAR, SCHEMA_IDS, SCHEMA_KINDS, SCHEMA_PROTOCOL, SCHEMA_SCENE,
    SCHEMA_SNAPSHOT,
};
pub use snapshot::{Digest, SnapshotManifest};

#[cfg(test)]
mod tests;
