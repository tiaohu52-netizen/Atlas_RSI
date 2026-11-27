use super::*;

#[test]
fn shipped_registry_matches_the_formula_library() {
    let (checked, issues) =
        registry_issues(SUMMARY_FORMULAS_JSON).expect("归属表必须能解析");
    assert!(checked > 0, "至少要核对到折叠量");
    assert!(issues.is_empty(), "归属表与公式库漂移：{issues:?}");
}

#[test]
fn drift_is_detected_not_silently_accepted() {
    let missing = r#"{"folds":{"mean":{"formula":"no_such_formula","param":"x"}},
                          "online_folds":{},"needs_formula":{}}"#;
    let (_, issues) = registry_issues(missing).unwrap();
    assert!(issues.iter().any(|item| item.contains("未分发")));

    let bad_port = r#"{"folds":{"mean":{"formula":"estimator_mean","param":"wrong"}},
                           "online_folds":{},"needs_formula":{}}"#;
    let (_, issues) = registry_issues(bad_port).unwrap();
    assert!(issues.iter().any(|item| item.contains("不一致")));

    let stale = r#"{"folds":{},"online_folds":{},
                        "needs_formula":{"estimator_mean":"still listed"}}"#;
    let (_, issues) = registry_issues(stale).unwrap();
    assert!(issues.iter().any(|item| item.contains("过时")));
}
