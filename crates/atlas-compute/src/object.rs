//! L0 对象的自述契约：`atlas.model/1`、`atlas.corpus/1`、`atlas.variable/1`、
//! `atlas.task/1`、`atlas.condition/1`。
//!
//! 对象是**坐标，不是值**：它们不参与算术，只回答「这个模型 / 语料 / 变量 /
//! 任务 / 条件声明了什么」。五类契约共享同一个公共头（`id / identity /
//! provenance / visibility / meta`），schema id 本身携带种类，因此线上不需要
//! 再写一个可能与 schema 矛盾的 `kind` 字段。
//!
//! facet 词表开放：缺项不会被补默认值，消费方读不到时如实报 `missing`。
//! 数量型 facet 可以被写成 `{value, unit}` 信封；写了 `unit` 就必须有
//! `value`，反之亦然——信封是声明，不是容器的自由附加物。
//!
//! 这些类型与 [`crate::identity::ComputationObject`] 可以互相转换：
//! 独立的对象产物用于声明与 `atlas check`，计算包内的对象用于算术求值。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::identity::{ComputationObject, ObjectKind, ObjectProvenance, Visibility};
use crate::{SCHEMA_CONDITION, SCHEMA_CORPUS, SCHEMA_MODEL, SCHEMA_TASK, SCHEMA_VARIABLE};

/// 五类对象契约的公共行为。
pub trait ObjectDeclaration {
    /// 该契约对应的对象种类。
    const KIND: ObjectKind;
    /// 该契约的 schema 标识。
    const SCHEMA_ID: &'static str;

    /// wire 上的 schema 字段。
    fn schema(&self) -> &str;
    /// 对象 id。
    fn id(&self) -> &str;
    /// facet 表。
    fn identity(&self) -> &Map<String, Value>;
    /// 溯源。
    fn provenance(&self) -> &ObjectProvenance;
    /// 可见度。
    fn visibility(&self) -> &Visibility;
    /// 自由补充。
    fn meta(&self) -> &Map<String, Value>;

    /// 转成计算包内的对象坐标。
    fn to_object(&self) -> ComputationObject {
        ComputationObject {
            id: self.id().to_string(),
            kind: Self::KIND,
            identity: self.identity().clone(),
            provenance: self.provenance().clone(),
            visibility: self.visibility().clone(),
            meta: self.meta().clone(),
        }
    }

    /// 契约自检；返回空 = 通过。
    fn violations(&self) -> Vec<String> {
        declaration_violations(
            Self::SCHEMA_ID,
            self.schema(),
            self.id(),
            self.identity(),
            self.provenance(),
            self.visibility(),
            self.meta(),
        )
    }
}

macro_rules! object_artifact {
    ($(#[$meta:meta])* $name:ident, $kind:expr, $schema:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
        pub struct $name {
            /// schema 标识。
            pub schema: String,
            /// 对象 id；在产物集合内唯一。
            pub id: String,
            /// facet 表（开放词表）。
            #[serde(default)]
            pub identity: Map<String, Value>,
            /// 溯源。
            #[serde(default)]
            pub provenance: ObjectProvenance,
            /// 对象对 Atlas 的可见度。
            #[serde(default = "crate::identity::default_visibility")]
            pub visibility: Visibility,
            /// 自由补充。
            #[serde(default)]
            pub meta: Map<String, Value>,
        }

        impl ObjectDeclaration for $name {
            const KIND: ObjectKind = $kind;
            const SCHEMA_ID: &'static str = $schema;

            fn schema(&self) -> &str {
                &self.schema
            }

            fn id(&self) -> &str {
                &self.id
            }

            fn identity(&self) -> &Map<String, Value> {
                &self.identity
            }

            fn provenance(&self) -> &ObjectProvenance {
                &self.provenance
            }

            fn visibility(&self) -> &Visibility {
                &self.visibility
            }

            fn meta(&self) -> &Map<String, Value> {
                &self.meta
            }
        }
    };
}

object_artifact!(
    /// `atlas.model/1`：模型自述。
    ///
    /// 最少 facet（有则用，缺则消费方报 missing）：`architecture`、`revision` /
    /// `digest`、`tokenizer`、`visibility`（weights / activations / io）、
    /// `modules` / `pathways`。
    ModelObject,
    ObjectKind::Model,
    SCHEMA_MODEL
);

object_artifact!(
    /// `atlas.corpus/1`：语料自述。
    ///
    /// 最少 facet：`source` / `format`、`version` / `digest`、`tokenizer`、
    /// `split`、`mixture`、`roles`。
    CorpusObject,
    ObjectKind::Corpus,
    SCHEMA_CORPUS
);

object_artifact!(
    /// `atlas.variable/1`：变量自述（训练算子 / 干预）。
    ///
    /// 最少 facet：`operator`、`targets`（pathways / modules）、`budget`、
    /// `support`、`matched_null`、`authority`。
    VariableObject,
    ObjectKind::Variable,
    SCHEMA_VARIABLE
);

object_artifact!(
    /// `atlas.task/1`：任务自述。
    ///
    /// 最少 facet：`objective`、`metric`（quantity + unit）、`split`、`reference`。
    TaskObject,
    ObjectKind::Task,
    SCHEMA_TASK
);

object_artifact!(
    /// `atlas.condition/1`：条件自述。
    ///
    /// 最少 facet：`precision`、`seed`、`context`、`backend` / `hardware`。
    ConditionObject,
    ObjectKind::Condition,
    SCHEMA_CONDITION
);

fn declaration_violations(
    expected_schema: &str,
    schema: &str,
    id: &str,
    identity: &Map<String, Value>,
    provenance: &ObjectProvenance,
    _visibility: &Visibility,
    meta: &Map<String, Value>,
) -> Vec<String> {
    let mut out = Vec::new();
    if schema != expected_schema {
        out.push(format!(
            "schema 必须是 `{expected_schema}`，收到 `{schema}`；对象种类由 schema 携带，不另写 kind"
        ));
    }
    if id.trim().is_empty() {
        out.push("id 是空字符串；对象必须有可引用 id".to_string());
    }
    if provenance
        .digest
        .as_deref()
        .is_some_and(|digest| digest.trim().is_empty())
    {
        out.push("provenance.digest 是空字符串；删掉或给出真实指纹".to_string());
    }
    for (name, value) in identity {
        if name.trim().is_empty() {
            out.push("identity 含空 facet 名；请给出真实 facet".to_string());
            continue;
        }
        check_facet(name, value, &mut out);
    }
    for key in meta.keys() {
        if key.trim().is_empty() {
            out.push("meta 含空键名；请给出真实键".to_string());
        }
    }
    out
}

/// 数量型 facet 信封：`{value, unit}` 必须成对；unit 非空，value 是同构数值。
fn check_facet(name: &str, value: &Value, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        return;
    };
    let has_value = map.contains_key("value");
    let has_unit = map.contains_key("unit");
    if has_value != has_unit {
        out.push(format!(
            "identity.{name} 的 `value` / `unit` 只给了一个；数量型 facet 必须成对声明"
        ));
        return;
    }
    if !has_unit {
        return;
    }
    let unit_ok = map
        .get("unit")
        .and_then(Value::as_str)
        .map(|unit| !unit.trim().is_empty())
        .unwrap_or(false);
    if !unit_ok {
        out.push(format!("identity.{name}.unit 必须是单位字符串"));
    }
    if !map.get("value").is_some_and(numeric_value) {
        out.push(format!(
            "identity.{name}.value 不是同构数值；数量型 facet 只声明数字或数字数组"
        ));
    }
}

fn numeric_value(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
        Value::Array(items) => items.iter().all(numeric_value),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
