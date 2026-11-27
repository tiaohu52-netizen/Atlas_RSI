//! K53 接入测试：闭式参照全部手算，独立于被测实现。

use serde_json::json;

use crate::typesys::*;

#[test]
fn hand_values_match() {
    let reading = evaluate_typesys(
        &serde_json::from_value(json!({"n": 1, "rules": 8})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.derivation_complexity, 8.0);
}

fn request(rules: u32, n: u32) -> TypeSysRequest {
    serde_json::from_value(json!({"n": n, "rules": rules})).unwrap()
}

/// 推导复杂度是声明的恒等回显（leading 阶 ≈ 规则数），本轮不迁公式、不改语义。
#[test]
fn derivation_complexity_stays_a_declared_identity_echo() {
    for rules in [0u32, 1, 8, 100] {
        let reading = evaluate_typesys(&request(rules, 1)).unwrap();
        assert_eq!(reading.derivation_complexity, rules as f64, "rules={rules}");
        assert_eq!(reading.status, "ready");
    }
    let reading = evaluate_typesys(&request(8, 1)).unwrap();
    assert!(
        reading.provenance.get("formula_bindings").is_none(),
        "恒等回显不得冒充公式绑定"
    );
    assert!(
        reading.provenance.get("evaluator").is_none(),
        "本轮没有公式求值路径，不得声明 evaluator"
    );
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_typesys(&request(8, 0)).unwrap_err();
    assert!(matches!(err, TypeSysError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}
