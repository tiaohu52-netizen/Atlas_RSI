//! 跨层递归报告的正反例：内核产物通过、改收敛标记被拒。

use super::*;

// ---- recursion.round_sound_2 ----



#[test]
fn cross_layer_report_passes_the_rule() {
    let violations = check_recursion_round_sound_2(&minimal_report2());
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_cross_layer_report_fails() {
    let mut value = minimal_report2();
    value["convergence"]["converged"] = json!(false);
    let violations = check_recursion_round_sound_2(&value);
    assert!(violations.iter().any(|v| v.message.contains("复算")), "{violations:?}");
}

#[test]
fn malformed_cross_layer_report_is_reported() {
    let violations = check_recursion_round_sound_2(&json!({"schema": "atlas.recursion_report/2"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

