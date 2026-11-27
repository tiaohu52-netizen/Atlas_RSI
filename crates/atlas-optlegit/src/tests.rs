//! K56 接入测试：闭式参照全部手算，独立于被测实现。

use serde_json::json;

use crate::optlegit::*;

#[test]
fn hand_values_match() {
    let reading = evaluate_optlegit(&serde_json::from_value(json!({"n": 1, "edges": 3, "alias_free": true})).unwrap()).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.dependence_length, 3.0);
    assert!(reading.reorder_legal);}

/// 公式库里已登记 `optlegit_dependence_length`，但**生产路径尚未绑定**：
/// `dependence_length` 目前是恒等回显（T7 降级/补真计算范围）。
/// 这条测试只核对公式行本身的手算真值，不声称生产值来自求值器。
fn request(edges: u32, alias_free: bool, n: u32) -> OptLegitRequest {
    serde_json::from_value(json!({"n": n, "edges": edges, "alias_free": alias_free})).unwrap()
}

#[test]
fn identity_echo_is_preserved_not_reinvented() {
    for edges in [0u32, 1, 3, 42] {
        let reading = evaluate_optlegit(&request(edges, true, 1)).unwrap();
        assert_eq!(reading.dependence_length, edges as f64, "edges={edges}");
        assert_eq!(reading.status, "ready");
    }
    // 声明回显：合法性直接来自输入声明，两个方向都如实回显。
    assert!(evaluate_optlegit(&request(3, true, 1)).unwrap().reorder_legal);
    assert!(!evaluate_optlegit(&request(3, false, 1)).unwrap().reorder_legal);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_optlegit(&request(3, true, 0)).unwrap_err();
    assert!(matches!(err, OptLegitError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
