//! atlas-store：内容寻址产物库、快照清单读写与版本迁移。
//!
//! 为什么不并进 atlas-core：契约层只回答「有哪些字段」，存储层回答「字节落在哪、怎么找回来」；
//! 混在一起会让 schema 生成器被迫理解文件系统。
//!
//! 磁盘布局（PROTOCOL §2）：
//!
//! ```text
//! <root>/
//! ├── objects/<hash[0:2]>/<hash>    不可变 blob：值、sidecar 都是 blob
//! └── snapshots/<id>/manifest.json  快照清单：bundles 是 {key: digest} 映射
//! ```
//!
//! 两条不变式：
//! 1. 同内容 ⇒ 同 digest ⇒ 同一个文件 ⇒ 只写一次（重复 put 不重写）。
//! 2. 清单只记 digest、不记文件名 ⇒ 改名或重写都不会打断引用。
//!
//! 与 atlas-core 的分工：atlas-core 的 `ValueRef` 是**值内联在 bundle 里**的传输形态
//! （`data_base64`），而落盘的 sidecar 不带字节，只带指向字节的 digest（PROTOCOL §2），
//! 所以值引用由本 crate 自己定义（`StoredValueRef`），dtype / digest 仍复用 atlas-core 的类型。

mod migrate;
mod model;
mod store;

#[cfg(test)]
mod tests;

pub use migrate::{migrate, migrate_v1_to_v2, migrate_v1_to_v2_with};
pub use model::{
    digest_of, BundleRef, BundleSidecar, Digest, Result, SidecarMeta, StoreError, StoredValueRef,
    ValuePayload, SCHEMA_SNAPSHOT_V1, SCHEMA_SNAPSHOT_V2,
};
pub(crate) use store::is_hex64;
pub use store::Store;
