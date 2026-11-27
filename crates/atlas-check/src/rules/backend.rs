//! 外部后端产物的语义 lint。
//!
//! `atlas.backend*` 的四类产物各有跨字段约束：`ok` 必须带值带单位、
//! 非 `ok` 不得带值、`selection.ok` 必须等于 `matches` 非空……这些规则
//! JSON Schema 表达不了，`atlas backend check` 已经实现；这里**直接复用**
//! 同一套校验，不再手写第二份判断。
//!
//! 为什么 `atlas check` 也要接这套：产物门的契约层只核对字段形状，
//! 一份「status=ok 却没有 unit」的结果能通过 schema 却无法被任何消费方
//! 解释成测量。语义层是同一个闸的一部分，不是另一个入口。

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::report::{violation, Violation};

use super::{
    FIX_BACKEND_SEMANTICS, ID_BACKEND_MANIFEST, ID_BACKEND_REQUEST, ID_BACKEND_RESULT,
    ID_BACKEND_SELECTION, TH_BACKEND_SEMANTICS,
};

/// 对四类后端产物做跨字段校验。
///
/// schema 无法识别时返回违规而不是空 Vec：空 Vec 会被上层当成「检查通过」，
/// 等于把没校验伪装成校验过了。
pub(crate) fn check_backend_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (id, messages) = match schema {
        atlas_backend::SCHEMA_BACKEND => (
            ID_BACKEND_MANIFEST,
            semantic_messages::<atlas_backend::BackendManifest>(artifact, |item| item.violations()),
        ),
        atlas_backend::SCHEMA_BACKEND_REQUEST => (
            ID_BACKEND_REQUEST,
            semantic_messages::<atlas_backend::BackendRequest>(artifact, |item| item.violations()),
        ),
        atlas_backend::SCHEMA_BACKEND_RESULT => (
            ID_BACKEND_RESULT,
            semantic_messages::<atlas_backend::BackendResult>(artifact, |item| item.violations()),
        ),
        atlas_backend::SCHEMA_BACKEND_SELECTION => (
            ID_BACKEND_SELECTION,
            semantic_messages::<atlas_backend::BackendSelection>(artifact, |item| {
                item.violations()
            }),
        ),
        other => (
            ID_BACKEND_MANIFEST,
            vec![format!(
                "schema `{other}` 不是 atlas.backend* 四类产物之一；本规则不猜契约"
            )],
        ),
    };
    messages
        .into_iter()
        .map(|message| violation(id, TH_BACKEND_SEMANTICS, FIX_BACKEND_SEMANTICS, &message))
        .collect()
}

/// 解析后调用 atlas-backend 自己的语义校验；解析失败也记成一条违规。
fn semantic_messages<T: DeserializeOwned>(
    artifact: &Value,
    check: impl FnOnce(&T) -> Vec<String>,
) -> Vec<String> {
    match serde_json::from_value::<T>(artifact.clone()) {
        Ok(value) => check(&value),
        Err(err) => vec![format!("后端产物无法按契约解析：{err}")],
    }
}
