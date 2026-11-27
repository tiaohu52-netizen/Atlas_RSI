//! `atlas.action_registry/1`：递归缺口 / 动作的开放词表权威。
//!
//! 既有核把缺口种类（[`GAP_KINDS`]）与动作种类（[`ACTION_KINDS`]）写成 Rust 常量白名单。
//! 基座要作用于命题层 / 参照层 / 内核层，词表必须能开放扩展，而不是每加一种动作就改 Rust。
//! 本契约把词表数据化：每个种类登记 `category + handler + remedy_schema + rule`，
//! 内置种类由 [`builtin_registry`] 给出，新种类经注册表声明。
//!
//! 规范化硬规则（`recursion.registry_sound`）：报告里出现的每个缺口 / 动作种类，
//! 要么在内置白名单内，要么在注册表里登记；**未注册种类是违例，不是「待实现」**。
//! 注册表本身也需要自洽：内置种类必须全部登记且标 `builtin`，种类不得重复。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    RecursionReport, ACTION_KINDS, ACTION_REFRESH_MEASUREMENT_BASIS, GAP_CLOSURE_MISSING,
    GAP_KINDS, GAP_MEASUREMENT_BASIS_INCOMPLETE, GAP_MEASUREMENT_BASIS_MISSING,
};

/// schema id。
pub const SCHEMA_ACTION_REGISTRY: &str = "atlas.action_registry/1";

/// 种类类别：动作。
pub const CATEGORY_ACTION: &str = "action";
/// 种类类别：缺口。
pub const CATEGORY_GAP: &str = "gap";
/// 类别白名单。
pub const CATEGORIES: [&str; 2] = [CATEGORY_ACTION, CATEGORY_GAP];

/// 命题与源码改进可提出的内置操作。
pub const EXTENDED_ACTION_KINDS: [&str; 9] = [
    "propose_law",
    "attack_proposition",
    "crystallize_law",
    "register_reference",
    "revise_law",
    "order_laws",
    "improve_kernel",
    "revalidate_instrument",
    "propose_proposition",
];

/// 全部内置动作种类（既有 6 + 新增 9）。
pub fn builtin_action_kinds() -> Vec<&'static str> {
    ACTION_KINDS
        .iter()
        .copied()
        .chain(EXTENDED_ACTION_KINDS.iter().copied())
        .collect()
}

/// 各类改进请求可报告的内置缺项。
pub const EXTENDED_GAP_KINDS: [&str; 11] = [
    "proposition_untested",
    "law_uncrystallized",
    "law_unreferenced",
    "reference_available",
    "law_refuted",
    "instrument_changed",
    "decidable_face_expanded",
    "kernel_improvement_recurring",
    GAP_CLOSURE_MISSING,
    GAP_MEASUREMENT_BASIS_MISSING,
    GAP_MEASUREMENT_BASIS_INCOMPLETE,
];

/// 全部内置缺口种类。
pub fn builtin_gap_kinds() -> Vec<&'static str> {
    GAP_KINDS
        .iter()
        .copied()
        .chain(EXTENDED_GAP_KINDS.iter().copied())
        .collect()
}

/// 一个登记的种类。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegistryEntry {
    /// 种类名（如 `cast_spec` / `axis_coverage` / `attack_proposition`）。
    pub kind: String,
    /// 类别（[`CATEGORIES`] 之一）。
    pub category: String,
    /// 处理者：动作是执行 operation（或 `external:<producer>`）；缺口是补救它的动作种类。
    pub handler: String,
    /// 补救 / 动作所遵循的契约 schema id。
    pub remedy_schema: String,
    /// 治理该种类产物的 check 规则 id（种类的可审计证明）。
    pub rule: String,
    /// 是否内置种类（内置种类由核直接产出，注册表为其登记处理者与契约）。
    #[serde(default)]
    pub builtin: bool,
}

/// `atlas.action_registry/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionRegistry {
    /// 格式版本。
    pub schema: String,
    /// 登记的种类。
    pub entries: Vec<RegistryEntry>,
}

fn builtin_entry(
    kind: &str,
    category: &str,
    handler: &str,
    remedy_schema: &str,
    rule: &str,
) -> RegistryEntry {
    RegistryEntry {
        kind: kind.into(),
        category: category.into(),
        handler: handler.into(),
        remedy_schema: remedy_schema.into(),
        rule: rule.into(),
        builtin: true,
    }
}

/// 内置词表，处理者与契约指向对应的 operation、schema 和规则。
pub fn builtin_registry() -> ActionRegistry {
    let action = |kind, handler, schema| {
        builtin_entry(
            kind,
            CATEGORY_ACTION,
            handler,
            schema,
            "recursion.round_sound",
        )
    };
    let entries = vec![
        action(
            "cast_spec",
            "external:foundry.cast_spec",
            "atlas.model_spec/1",
        ),
        action(
            "measure_spec",
            "external:session.measure",
            "atlas.foundry_report/1",
        ),
        action(
            "restore_target",
            "external:session.remeasure",
            "atlas.foundry_report/1",
        ),
        action(
            "extend_capability",
            "capability.crystallize",
            "atlas.component_definition/1",
        ),
        action(
            "extend_producer",
            "external:producer.extend",
            "atlas.model_spec/1",
        ),
        action(
            "refresh_closure",
            "capability.closure",
            "atlas.capability_closure/1",
        ),
        builtin_entry(
            "propose_law",
            CATEGORY_ACTION,
            "proposition.define",
            "atlas.proposition/1",
            "proposition.sound",
        ),
        builtin_entry(
            "attack_proposition",
            CATEGORY_ACTION,
            "proposition.attack",
            "atlas.counterexample/1",
            "counterexample.sound",
        ),
        builtin_entry(
            "crystallize_law",
            CATEGORY_ACTION,
            "proposition.crystallize",
            "atlas.law/1",
            "law.sound",
        ),
        builtin_entry(
            "register_reference",
            CATEGORY_ACTION,
            "proposition.accept_reference",
            "atlas.reference_acceptance/1",
            "proposition.reference_acceptance_sound",
        ),
        builtin_entry(
            "revise_law",
            CATEGORY_ACTION,
            "proposition.propose_revision",
            "atlas.law_revision/1",
            "proposition.law_revision_sound",
        ),
        builtin_entry(
            "order_laws",
            CATEGORY_ACTION,
            "proposition.order_laws",
            "atlas.law_quality_order/1",
            "proposition.law_quality_order_sound",
        ),
        builtin_entry(
            "improve_kernel",
            CATEGORY_ACTION,
            "external:kernel.improve",
            "atlas.kernel_improvement_plan/1",
            "recursion.kernel_improvement_plan_sound",
        ),
        builtin_entry(
            "revalidate_instrument",
            CATEGORY_ACTION,
            "recursion.invalidate_instrument",
            "atlas.instrument_invalidation/1",
            "recursion.instrument_invalidation_sound",
        ),
        builtin_entry(
            "propose_proposition",
            CATEGORY_ACTION,
            "proposition.define",
            "atlas.proposition/1",
            "proposition.sound",
        ),
        builtin_entry(
            "axis_coverage",
            CATEGORY_GAP,
            "cast_spec",
            "atlas.model_spec/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "axis_unreachable",
            CATEGORY_GAP,
            "extend_producer",
            "atlas.model_spec/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "spec_coverage",
            CATEGORY_GAP,
            "cast_spec",
            "atlas.model_spec/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "evidence_gap",
            CATEGORY_GAP,
            "restore_target",
            "atlas.foundry_report/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "measurement_gap",
            CATEGORY_GAP,
            "measure_spec",
            "atlas.foundry_report/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "capability_frontier",
            CATEGORY_GAP,
            "extend_capability",
            "atlas.component_definition/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "closure_truncated",
            CATEGORY_GAP,
            "refresh_closure",
            "atlas.capability_closure/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "action_budget",
            CATEGORY_GAP,
            "kernel.rebudget",
            "atlas.recursion_request/1",
            "recursion.round_sound",
        ),
        builtin_entry(
            "proposition_untested",
            CATEGORY_GAP,
            "attack_proposition",
            "atlas.counterexample/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "law_uncrystallized",
            CATEGORY_GAP,
            "crystallize_law",
            "atlas.law/1",
            "law.sound",
        ),
        builtin_entry(
            "law_unreferenced",
            CATEGORY_GAP,
            "crystallize_law",
            "atlas.law_reference/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "reference_available",
            CATEGORY_GAP,
            "register_reference",
            "atlas.reference_acceptance/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "law_refuted",
            CATEGORY_GAP,
            "revise_law",
            "atlas.law_revision/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "instrument_changed",
            CATEGORY_GAP,
            "revalidate_instrument",
            "atlas.instrument_invalidation/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "decidable_face_expanded",
            CATEGORY_GAP,
            "propose_proposition",
            "atlas.proposition/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            "kernel_improvement_recurring",
            CATEGORY_GAP,
            "improve_kernel",
            "atlas.kernel_improvement_plan/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            GAP_CLOSURE_MISSING,
            CATEGORY_GAP,
            "refresh_closure",
            "atlas.capability_closure/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            ACTION_REFRESH_MEASUREMENT_BASIS,
            CATEGORY_ACTION,
            "capability.basis",
            "atlas.measurement_basis/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            GAP_MEASUREMENT_BASIS_MISSING,
            CATEGORY_GAP,
            "refresh_measurement_basis",
            "atlas.measurement_basis/1",
            "recursion.round_sound_2",
        ),
        builtin_entry(
            GAP_MEASUREMENT_BASIS_INCOMPLETE,
            CATEGORY_GAP,
            "refresh_measurement_basis",
            "atlas.measurement_basis/1",
            "recursion.round_sound_2",
        ),
    ];
    ActionRegistry {
        schema: SCHEMA_ACTION_REGISTRY.into(),
        entries,
    }
}

/// 注册表自洽判定核（规则 `recursion.registry_sound` 的注册表侧）。
pub fn registry_violations(registry: &ActionRegistry) -> Vec<String> {
    let mut out = Vec::new();
    if registry.schema != SCHEMA_ACTION_REGISTRY {
        out.push(format!(
            "schema 必须是 `{SCHEMA_ACTION_REGISTRY}`，得到 `{}`",
            registry.schema
        ));
    }
    if registry.entries.is_empty() {
        out.push("entries 为空：注册表至少要登记内置词表".into());
    }
    let mut by_key: BTreeMap<(String, String), &RegistryEntry> = BTreeMap::new();
    for entry in &registry.entries {
        let label = format!("entry[{}:{}]", entry.category, entry.kind);
        if entry.kind.trim().is_empty() {
            out.push(format!("{label}: kind 不能为空"));
        }
        if !CATEGORIES.contains(&entry.category.as_str()) {
            out.push(format!("{label}: 未知 category `{}`", entry.category));
        }
        if entry.handler.trim().is_empty() {
            out.push(format!("{label}: handler 不能为空"));
        }
        if entry.remedy_schema.trim().is_empty() {
            out.push(format!("{label}: remedy_schema 不能为空"));
        }
        if entry.rule.trim().is_empty() {
            out.push(format!("{label}: rule 不能为空"));
        }
        let key = (entry.category.clone(), entry.kind.clone());
        if by_key.insert(key, entry).is_some() {
            out.push(format!("{label}: 种类重复登记"));
        }
    }
    // 内置种类必须全部登记且标 builtin。
    for kind in builtin_action_kinds() {
        match by_key.get(&(CATEGORY_ACTION.into(), kind.into())) {
            None => out.push(format!("内置动作种类 `{kind}` 未在注册表登记")),
            Some(entry) if !entry.builtin => {
                out.push(format!("内置动作种类 `{kind}` 必须标 builtin=true"));
            }
            _ => {}
        }
    }
    for kind in builtin_gap_kinds() {
        match by_key.get(&(CATEGORY_GAP.into(), kind.into())) {
            None => out.push(format!("内置缺口种类 `{kind}` 未在注册表登记")),
            Some(entry) if !entry.builtin => {
                out.push(format!("内置缺口种类 `{kind}` 必须标 builtin=true"));
            }
            _ => {}
        }
    }
    out
}

/// 报告侧判定：报告里每个缺口 / 动作种类必须内置或已注册（未注册 = 违例）。
pub fn unregistered_kinds(report: &RecursionReport, registry: &ActionRegistry) -> Vec<String> {
    let registered: BTreeSet<(String, String)> = registry
        .entries
        .iter()
        .map(|entry| (entry.category.clone(), entry.kind.clone()))
        .collect();
    let builtin_actions = builtin_action_kinds();
    let builtin_gaps = builtin_gap_kinds();
    let mut out = Vec::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    for gap in &report.gaps {
        let key = (CATEGORY_GAP.to_string(), gap.kind.clone());
        if !seen.insert(key.clone()) {
            continue;
        }
        if !builtin_gaps.contains(&gap.kind.as_str()) && !registered.contains(&key) {
            out.push(format!(
                "缺口种类 `{}` 未注册（不在内置白名单也不在 action_registry）",
                gap.kind
            ));
        }
    }
    for action in &report.actions {
        let key = (CATEGORY_ACTION.to_string(), action.kind.clone());
        if !seen.insert(key.clone()) {
            continue;
        }
        if !builtin_actions.contains(&action.kind.as_str()) && !registered.contains(&key) {
            out.push(format!(
                "动作种类 `{}` 未注册（不在内置白名单也不在 action_registry）",
                action.kind
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests;
