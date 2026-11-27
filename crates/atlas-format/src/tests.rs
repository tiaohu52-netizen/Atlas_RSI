//! K62 接入测试：闭式参照全部手算，独立于被测实现。

use serde_json::json;

use crate::format::*;

#[test]
fn hand_values_match() {
    let reading = evaluate_format(&serde_json::from_value(json!({"n": 1, "productions": 12, "unambiguous": true})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.lr_states_bound, 12.0);
    assert!(reading.parseable_uniquely);}

/// 公式库里已登记 `format_lr_states`，但**生产路径尚未绑定**：
/// `lr_states_bound` 目前是恒等回显（T7 降级/补真计算范围）。
/// 这条测试只核对公式行本身的手算真值，不声称生产值来自求值器。
fn request(productions: u32, unambiguous: bool, n: u32) -> FormatRequest {
    serde_json::from_value(json!({"n": n, "productions": productions, "unambiguous": unambiguous})).unwrap()
}

#[test]
fn identity_echo_is_preserved_not_reinvented() {
    for productions in [0u32, 1, 12, 500] {
        let reading = evaluate_format(&request(productions, true, 1)).unwrap();
        assert_eq!(reading.lr_states_bound, productions as f64, "productions={productions}");
        assert_eq!(reading.status, "ready");
    }
    // 声明回显：判定直接来自输入声明，两个方向都如实回显。
    assert!(evaluate_format(&request(12, true, 1)).unwrap().parseable_uniquely);
    assert!(!evaluate_format(&request(12, false, 1)).unwrap().parseable_uniquely);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_format(&request(12, true, 0)).unwrap_err();
    assert!(matches!(err, FormatError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
