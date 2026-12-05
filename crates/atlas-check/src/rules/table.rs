//! Concrete lint and infer rule tables.
//!
//! Kept separate from `mod.rs` so the module only owns constants and query
//! entry points; the tables are data, not orchestration.

use super::*;

mod bundle_scene_rules;
mod foundry_rules;
mod infer_rules;
mod producer_rules;
mod proposition_rules;
mod protocol_backend_rules;
mod recursion_rules;
mod rsi_rules;
mod semantic_rules;

/// 语义 lint 层规则表：按规则族分组，行序与原表逐条一致。
pub(super) fn lint_registry() -> Vec<Rule> {
    let mut rules = Vec::new();
    rules.extend(bundle_scene_rules::entries());
    rules.extend(protocol_backend_rules::entries());
    rules.extend(semantic_rules::entries());
    rules.extend(producer_rules::entries());
    rules.extend(foundry_rules::entries());
    rules.extend(recursion_rules::entries());
    rules.extend(rsi_rules::entries());
    rules.extend(proposition_rules::entries());
    rules
}

/// 产物反推层规则表。
pub(super) fn infer_registry() -> Vec<Rule> {
    infer_rules::entries()
}
