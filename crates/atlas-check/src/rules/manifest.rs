//! 模型清单的跨字段一致性（`atlas.model_manifest/1`）。
//!
//! 契约层（schemars 生成的 schema）已经能保证「必填字段在、类型对」；这一条补的是
//! schema 说不了的**成对关系**：`roles` 与 `role_params` 必须一一对应、
//! `structure.n_unmapped` 必须等于 `unmapped` 的长度、层号不得重复、
//! `n_params` 与「有没有角色」不能互相矛盾。
//!
//! 为什么值得单独一条规则：清单此前挂着 `atlas.declaration/1` / `/2`，
//! 那两个 id 在注册表里是 legacy，`atlas check` 对它们明说「没有 Rust 类型契约，
//! 未做字段级校验」—— 也就是说这两个不一致以前**一定**不会红。

use atlas_core::ModelManifest;
use serde_json::Value;

use super::*;
use crate::report::{violation, Violation};

pub(crate) fn check_model_manifest(artifact: &Value) -> Vec<Violation> {
    // 解不出来的是契约层的活（必填/类型），这里不重复报，也不猜一份「大概像」的清单。
    let Ok(manifest) = serde_json::from_value::<ModelManifest>(artifact.clone()) else {
        return Vec::new();
    };
    manifest
        .violations("model_manifest")
        .into_iter()
        .map(|message| violation(ID_MANIFEST_CONSISTENCY, TH_MANIFEST_CONSISTENCY,
                                 FIX_MANIFEST_CONSISTENCY, &message))
        .collect()
}
