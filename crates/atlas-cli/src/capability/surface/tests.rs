use super::*;

#[test]
fn condition_lists_are_open_vocabulary_but_never_blank() {
    let parsed = parse_conditions("split=train, alpha =2").expect("conditions");
    assert_eq!(parsed["split"], "train");
    assert_eq!(parsed["alpha"], "2");
    assert!(parse_conditions("").expect("empty").is_empty());
    assert_eq!(
        parse_conditions("split=train,quality=high")
            .expect("two conditions")
            .len(),
        2
    );
    assert!(parse_conditions("split").is_err());
    assert!(parse_conditions("split=").is_err());
    assert!(parse_conditions("=train").is_err());
}

#[test]
fn lists_trim_and_drop_empties() {
    assert_eq!(split_list(" a , ,b ,, a "), vec!["a".to_string(), "b".to_string(), "a".to_string()]);
    assert!(split_list(" , ").is_empty());
}

#[test]
fn budgets_must_be_positive_and_are_never_invented() {
    assert_eq!(budget("3", "depth").expect("budget"), 3);
    assert!(budget("0", "depth").is_err());
    assert!(budget("x", "depth").is_err());
}

#[test]
fn receipt_operations_are_collected_in_deterministic_order() {
    let receipts = vec![json!({
        "plan": {"nodes": [
            {"operation": "z.op"},
            {"operation": "a.op"},
            {"operation": "z.op"},
        ]}
    })];
    assert_eq!(receipt_operations(&receipts), vec!["a.op".to_string(), "z.op".to_string()]);
}
