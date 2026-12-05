//! K63 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::repro::*;

fn request(steps: u32, deterministic: bool, n: u32) -> ReproRequest {
    serde_json::from_value(json!({
        "n": n, "steps": steps, "deterministic": deterministic
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_repro(&request(7, true, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["dependency_closure"].as_str(), Some("repro_dependency_closure"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("repro_dependency_closure").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("repro_dependency_closure", &[Value::Scalar(7.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("repro_dependency_closure 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.dependency_closure, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn closure_matches_independent_oracle_across_points() {
    // 独立手算：依赖闭包上界 = 构建步数（每步至多引入一个新依赖），逐点整数真值。
    for (steps, oracle) in [(0u32, 0.0f64), (1, 1.0), (7, 7.0), (100, 100.0), (1024, 1024.0)] {
        let reading = evaluate_repro(&request(steps, true, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.dependency_closure, oracle, "steps={steps}");
        assert!(reading.reproducible, "deterministic=true 应可复现");
    }
    // 非确定性构建 ⇒ 不可复现（声明透传，不是算术）。
    let reading = evaluate_repro(&request(7, false, 1)).unwrap();
    assert!(!reading.reproducible);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_repro(&request(7, true, 0)).unwrap_err();
    assert!(matches!(err, ReproError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
