//! 规则集单例：编译一次、全局复用，并导出规则原文。
//!
//! 规则数据只有一份：`data/weight_structure_rules.json`，嵌进二进制的那份与磁盘
//! 逐字节一致（一致性由测试守住——不存在第二份定义）。

use std::sync::OnceLock;

use super::structure_model::RuleSet;
/// 数据文件的 schema 标识（数据自描述）。
pub const SCHEMA_WEIGHT_STRUCTURE_RULES: &str = "atlas.weight_structure_rules/1";

/// 规则数据：嵌进二进制的那一份（与 `data/weight_structure_rules.json` 逐字节一致，
/// 一致性由测试守住——不存在第二份定义）。
const RULES_JSON: &str = include_str!("../data/weight_structure_rules.json");

/// 规则集单例（编译一次）。
pub(crate) fn rules() -> &'static RuleSet {
    static RULES: OnceLock<RuleSet> = OnceLock::new();
    RULES.get_or_init(|| {
        serde_json::from_str(RULES_JSON).expect("weight_structure_rules.json 必须是合法 JSON")
    })
}

/// 导出一份规则集（供测试与工具使用）。
pub fn rule_set() -> &'static RuleSet {
    rules()
}

/// 数据原文（供一致性测试）。
pub fn rules_json() -> &'static str {
    RULES_JSON
}
