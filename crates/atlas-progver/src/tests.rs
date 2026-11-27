//! K54 接入测试：闭式参照全部手算，独立于被测实现。

use serde_json::json;

use crate::progver::*;

#[test]
fn hand_values_match() {
    let reading = evaluate_progver(&serde_json::from_value(json!({"n": 1, "statements": 5})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.wp_depth, 5.0);
    assert!(reading.hoare_composable);}

/// 公式库里已登记 `progver_wp_depth`，但**生产路径尚未绑定**：
/// `wp_depth` 目前是恒等回显（T7 降级/补真计算范围）。
/// 这条测试只核对公式行本身的手算真值，不声称生产值来自求值器。
fn request(statements: u32, n: u32) -> ProgVerRequest {
    serde_json::from_value(json!({"n": n, "statements": statements})).unwrap()
}

#[test]
fn identity_and_constant_echoes_are_preserved_not_reinvented() {
    for statements in [0u32, 1, 5, 77] {
        let reading = evaluate_progver(&request(statements, 1)).unwrap();
        assert_eq!(reading.wp_depth, statements as f64, "statements={statements}");
        // 常量回显：可组合性恒为 true，本轮不改判定语义。
        assert!(reading.hoare_composable);
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn optional_precondition_strength_still_parses() {
    let parsed: ProgVerRequest =
        serde_json::from_value(json!({"n": 1, "statements": 5, "precondition_strength": 0.5})).unwrap();
    assert_eq!(parsed.precondition_strength, Some(0.5));
    assert_eq!(evaluate_progver(&parsed).unwrap().status, "ready");
    assert_eq!(request(5, 1).precondition_strength, None);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_progver(&request(5, 0)).unwrap_err();
    assert!(matches!(err, ProgVerError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
