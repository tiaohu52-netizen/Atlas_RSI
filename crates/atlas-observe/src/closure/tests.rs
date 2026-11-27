use super::*;

#[test]
fn message_carries_rule_tag() {
    let text = message(RULE_ORPHAN, "阈值 ≥ 1");
    assert!(text.starts_with("[observe.orphan_value]"));
    assert!(text.contains("阈值 ≥ 1"));
}

#[test]
fn display_matches_violation_render() {
    let item = violation(RULE_ORPHAN, "n#p", "阈值 ≥ 1；请接线");
    assert_eq!(
        item.to_string(),
        "[observe.orphan_value] n#p: 阈值 ≥ 1；请接线"
    );
    // 与 `Violation::render()`（`[code] subject: message`）同一形状。
    let rendered = crate::violation::Violation::new(RULE_ORPHAN, "n#p", "阈值 ≥ 1；请接线");
    assert_eq!(item.to_string(), rendered.render());
}

#[test]
fn serializes_as_structured_fields() {
    let item = violation(RULE_ORPHAN, "n#p", "阈值 ≥ 1");
    let value = serde_json::to_value(&item).unwrap();
    assert_eq!(value["rule"], "observe.orphan_value");
    assert_eq!(value["subject"], "n#p");
    assert_eq!(value["message"], "阈值 ≥ 1");
}
