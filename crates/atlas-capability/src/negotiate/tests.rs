use super::*;

#[test]
fn blocked_walk_finds_false_and_not_ready() {
    let document = serde_json::json!({
        "capabilities": {"execution": false, "parameter_surface": true},
        "execution": {"status": "not_ready", "reason": "只暴露参数面"},
    });
    let blocked = blocked_declarations(&document, "provider");
    assert!(blocked.iter().any(|(path, _)| path == "provider.capabilities.execution"), "{blocked:?}");
    assert!(blocked.iter().any(|(path, _)| path == "provider.execution.status"));
}

#[test]
fn ready_declarations_are_not_blocked() {
    let document = serde_json::json!({"available": true, "execution": {"status": "ready"}});
    assert!(blocked_declarations(&document, "p").is_empty());
}
