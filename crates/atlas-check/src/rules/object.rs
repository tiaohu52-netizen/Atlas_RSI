//! 五类 L0 对象自述的语义 lint。
//!
//! JSON Schema 已经保证字段形状；这里补 schema 表达不了的规则：
//! schema id 必须与对象种类一致、id 非空、数量型 facet 的 `value` / `unit`
//! 必须成对。`atlas_compute` 是唯一实现，不在这里重写判断。

use serde_json::Value;

use crate::report::{violation, Violation};

use atlas_compute::ObjectDeclaration;

use super::compute::messages_of;
use super::{
    FIX_OBJECT_SEMANTICS, ID_OBJECT_CONDITION, ID_OBJECT_CORPUS, ID_OBJECT_MODEL, ID_OBJECT_TASK,
    ID_OBJECT_VARIABLE, TH_OBJECT_SEMANTICS,
};

/// 对 model / corpus / variable / task / condition 做跨字段校验。
pub(super) fn check_object_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let rule = match schema {
        atlas_compute::SCHEMA_MODEL => ID_OBJECT_MODEL,
        atlas_compute::SCHEMA_CORPUS => ID_OBJECT_CORPUS,
        atlas_compute::SCHEMA_VARIABLE => ID_OBJECT_VARIABLE,
        atlas_compute::SCHEMA_TASK => ID_OBJECT_TASK,
        atlas_compute::SCHEMA_CONDITION => ID_OBJECT_CONDITION,
        _ => ID_OBJECT_MODEL,
    };
    let messages = match schema {
        atlas_compute::SCHEMA_MODEL => {
            messages_of::<atlas_compute::ModelObject>(artifact, |item| item.violations())
        }
        atlas_compute::SCHEMA_CORPUS => {
            messages_of::<atlas_compute::CorpusObject>(artifact, |item| item.violations())
        }
        atlas_compute::SCHEMA_VARIABLE => {
            messages_of::<atlas_compute::VariableObject>(artifact, |item| item.violations())
        }
        atlas_compute::SCHEMA_TASK => {
            messages_of::<atlas_compute::TaskObject>(artifact, |item| item.violations())
        }
        atlas_compute::SCHEMA_CONDITION => {
            messages_of::<atlas_compute::ConditionObject>(artifact, |item| item.violations())
        }
        other => vec![format!(
            "schema `{other}` 不是五类 L0 对象之一；本规则不猜契约"
        )],
    };
    messages
        .into_iter()
        .map(|message| violation(rule, TH_OBJECT_SEMANTICS, FIX_OBJECT_SEMANTICS, &message))
        .collect()
}
