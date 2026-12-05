//! 动作注册表的正反例：内置注册表通过、缺内置条目被拒。

use super::*;

// ---- recursion.registry_sound ----

use atlas_recursion::builtin_registry;

#[test]
fn builtin_registry_passes_the_rule() {
    let value = serde_json::to_value(builtin_registry()).unwrap();
    let violations = check_recursion_registry_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn registry_missing_builtin_fails_the_rule() {
    let mut registry = builtin_registry();
    registry.entries.retain(|e| e.kind != "refresh_closure");
    let value = serde_json::to_value(registry).unwrap();
    let violations = check_recursion_registry_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("refresh_closure")), "{violations:?}");
}

#[test]
fn malformed_registry_is_reported_not_panicked() {
    let violations = check_recursion_registry_sound(&json!({"schema": "atlas.action_registry/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

