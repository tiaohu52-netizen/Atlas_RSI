//! K53 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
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

/// 推导复杂度是声明的恒等回显（leading 阶 ≈ 规则数）。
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

/// 恒等回显是**显式不迁**：标签必须与路径一致（路径是恒等，就不得声称公式求值）。
#[test]
fn derivation_complexity_is_declared_not_formula_and_label_matches_the_path() {
    let reading = evaluate_typesys(&request(8, 1)).unwrap();
    assert_eq!(reading.provenance["source"].as_str(), Some("declared_inputs"));
    let label = &reading.provenance["declared_not_formula"]["derivation_complexity"];
    assert_eq!(label["kind"].as_str(), Some("independent_reference"), "{label:?}");
    assert_eq!(label["subkind"].as_str(), Some("identity_echo"), "{label:?}");
    assert!(
        reading.provenance.get("formula_bindings").is_none(),
        "恒等回显不得冒充公式绑定"
    );
    // 路径确实是恒等：读数逐位等于声明的规则数。
    for rules in [0u32, 1, 8, 100, u32::MAX] {
        let reading = evaluate_typesys(&request(rules, 1)).unwrap();
        assert_eq!(reading.derivation_complexity, rules as f64, "rules={rules}");
    }

    // 对照：库内登记行本身也是恒等（eval(n) == n），没有独立算术可迁。
    let lib = library();
    for rules in [0.0f64, 1.0, 8.0, 100.0] {
        let formula = match lib
            .eval("typesys_derivation", &[Value::Scalar(rules)])
            .unwrap()
            .unwrap()
        {
            Value::Scalar(v) => v,
            other => panic!("typesys_derivation 应返回标量，得到 {other:?}"),
        };
        assert_eq!(formula, rules, "库内登记行是恒等：{rules}");
    }
}
