use super::*;
use crate::canonicalize::tests_support::answer;

#[test]
fn same_task_and_rule_compare_by_canonical_set() {
    let a = answer("capital", "choice", "kv-choice", "new_york");
    let b = answer("capital", "choice", "kv-choice", "new_york");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "same");
}

#[test]
fn different_tasks_are_incomparable() {
    let a = answer("capital", "choice", "kv-choice", "new_york");
    let b = answer("largest_city", "choice", "kv-choice", "new_york");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "incomparable");
    assert!(result.reason.contains("任务不同"));
}

#[test]
fn different_rules_are_incomparable() {
    let a = answer("capital", "choice", "rule-a", "new_york");
    let b = answer("capital", "choice", "rule-b", "new_york");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "incomparable");
    assert!(result.reason.contains("规范化规则不同"));
}

#[test]
fn ambiguous_side_is_undetermined() {
    let mut a = answer("capital", "choice", "kv-choice", "new_york");
    a.status = "ambiguous".into();
    a.canonical = vec!["new_york".into(), "ny_state".into()];
    let b = answer("capital", "choice", "kv-choice", "new_york");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "undetermined");
}

#[test]
fn disjoint_answers_are_different() {
    let a = answer("capital", "choice", "kv-choice", "new_york");
    let b = answer("capital", "choice", "kv-choice", "boston");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "different");
}

#[test]
fn partial_overlap_is_not_same() {
    let mut a = answer("capital", "choice", "kv-choice", "new_york");
    a.canonical = vec!["new_york".into(), "ny_state".into()];
    let b = answer("capital", "choice", "kv-choice", "new_york");
    let result = compare(&CompareRequest { left: a, right: b });
    assert_eq!(result.status, "undetermined");
    assert_eq!(result.shared, vec!["new_york".to_string()]);
}
