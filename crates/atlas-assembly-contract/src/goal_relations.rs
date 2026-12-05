//! 目标关系表契约（`atlas.goal_relations/1`）。
//!
//! 关系表把 concept id 映射到在目录公布的目标语言里命名它的表面形式：Latin 表面
//! 按整词匹配，CJK 表面按两字以上子串匹配。契约只在这里声明一次（Rust 类型），
//! `atlas schema --all --out schemas` 生成的 schema 是 Python 侧的唯一来源：
//! Python 只查 `schema_id("goal_relations")`，不写字面量（PY-7）。
//!
//! 为什么住在本 crate：这份表随相似度裁决跨 planner→caller 边界报出，写进了
//! `docs/RESEARCH_GOAL_DISPATCH.md`，属于被声明的证据字段，应有真实契约。
//! `atlas-assembly` 与注册表都看得见本 crate，声明放在这里不会造出依赖环。
//!
//! 写法纪律（照本 crate 已登记 kind 的风格）：
//!
//! * 键集合已知的对象 `deny_unknown_fields` ⇒ schema 里 `additionalProperties: false`；
//! * 空清单、空字符串、单字 CJK 表面在 schema 层就不可通过（`minItems` /
//!   `minLength` / `pattern`），不是靠读者自觉；
//! * 表面形式的词形规则只写一次（[`SURFACE_PATTERN`]），由单元测试钉住生成结果。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 关系表契约 id。
pub const SCHEMA_GOAL_RELATIONS: &str = "atlas.goal_relations/1";

/// 表面形式的词形：整词 Latin 记号（`[a-z0-9_]+`），或两字以上的 CJK 子串。
///
/// 单字 CJK（`测`）与夹其它字符的形式（`abc测`）都不在这两种词形里。
/// 这是登记在 [`crate::schema::SCHEMA_IDS`] 的 `goal_relations` 的 `pattern`，
/// 生成结果由本模块的单元测试钉住。
pub const SURFACE_PATTERN: &str = r"^(?:[a-z0-9_]+|[\u4e00-\u9fff]{2,})$";

/// 一条 concept 关系：concept id 与命名它的表面形式清单。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GoalRelation {
    /// concept id；空字符串不可通过。
    #[schemars(length(min = 1))]
    pub concept: String,
    /// 表面形式清单；空清单不可通过。
    #[schemars(length(min = 1), inner(length(min = 2), regex(pattern = r"^(?:[a-z0-9_]+|[\u4e00-\u9fff]{2,})$")))]
    pub surfaces: Vec<String>,
}

/// 目标关系表（`atlas.goal_relations/1`）。
///
/// 一行一条 concept：`concept` 唯一，`surfaces` 至少一条。同一表面形式不得被两个
/// concept 抢注——那会让读者按先到先得静默丢一个所有者，JSON Schema 表达不了这条，
/// 由 Python 侧的读取者校验（`atlas_runtime/goal_relations.py`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GoalRelations {
    /// 契约 id。
    pub schema: String,
    /// 每条 concept 关系一行；空表不可通过。
    #[schemars(length(min = 1))]
    pub relations: Vec<GoalRelation>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// 走**注册表出口**取 schema：模块自己再造一份 `schema_of` 就会有第二个映射。
    fn root() -> Value {
        crate::schema::schema_of("goal_relations")
            .expect("goal_relations 已登记在 crates/atlas-assembly-contract/src/schema.rs")
    }

    fn definition<'a>(root: &'a Value, name: &str) -> &'a Value {
        root.get("definitions")
            .and_then(|definitions| definitions.get(name))
            .unwrap_or_else(|| panic!("schema 里没有定义 {name}"))
    }

    fn required(schema: &Value) -> Vec<String> {
        schema
            .get("required")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 根对象与行对象都必须闭合：比真实产物更松的契约不许存在。
    #[test]
    fn the_relation_table_shape_is_closed_and_requires_its_keys() {
        let root = root();
        assert_eq!(root.get("additionalProperties"), Some(&Value::Bool(false)));
        let row = definition(&root, "GoalRelation");
        assert_eq!(row.get("additionalProperties"), Some(&Value::Bool(false)));
        assert_eq!(required(&root), vec!["relations", "schema"]);
        assert_eq!(required(row), vec!["concept", "surfaces"]);
    }

    /// 空表面清单、单字 CJK 表面、空 concept 在 schema 层就被挡：不是读者自觉。
    #[test]
    fn empty_surfaces_and_malformed_surface_forms_are_rejected_by_the_shape() {
        let root = root();
        let row = definition(&root, "GoalRelation");
        let surfaces = row
            .pointer("/properties/surfaces")
            .expect("surfaces 必须是声明的属性");
        assert_eq!(surfaces.get("minItems"), Some(&Value::from(1)));
        let items = surfaces.get("items").expect("surfaces 必须有 items 约束");
        assert_eq!(items.get("minLength"), Some(&Value::from(2)));
        assert_eq!(
            items.get("pattern").and_then(|value| value.as_str()),
            Some(SURFACE_PATTERN)
        );
        let concept = row
            .pointer("/properties/concept")
            .expect("concept 必须是声明的属性");
        assert_eq!(concept.get("minLength"), Some(&Value::from(1)));
        let relations = root
            .pointer("/properties/relations")
            .expect("relations 必须是声明的属性");
        assert_eq!(relations.get("minItems"), Some(&Value::from(1)));
    }
}
