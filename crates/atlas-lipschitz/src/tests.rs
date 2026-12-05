//! K74 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::lipschitz::*;

fn request(layer_norms: f64, temperature: Option<f64>, n: u32) -> LipschitzRequest {
    let mut value = json!({"n": n, "layer_norms": layer_norms});
    if let Some(t) = temperature {
        value["temperature"] = json!(t);
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_lipschitz(&request(2.5, Some(0.5), 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["lipschitz_bound"].as_str(), Some("lipschitz_product"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("lipschitz_product").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("lipschitz_product", &[Value::Scalar(2.5)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("lipschitz_product 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.lipschitz_bound, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn bound_matches_independent_oracle_across_layer_products() {
    // 独立手算 ∏‖W_i‖：先按显式层范数逐层相乘得到声明积，再核对读数，不取自被测实现。
    for (layer_norms, oracle) in [
        (1.0f64, 1.0f64),      // 1·1
        (2.5, 2.5),            // 单层 2.5
        (3.0, 3.0),            // 1.5·2
        (8.0, 8.0),            // 2·2·2
        (1024.0, 1024.0),      // 2^10
    ] {
        let reading = evaluate_lipschitz(&request(layer_norms, None, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.lipschitz_bound, oracle, "layer_norms={layer_norms}");
        // 温度缺省 ⇒ 不报缩放（不是补 0）。
        assert_eq!(reading.temperature_scaling, None, "layer_norms={layer_norms}");
    }
    // 显式温度只是透传声明，不参与上界算术。
    let reading = evaluate_lipschitz(&request(4.0, Some(0.25), 1)).unwrap();
    assert_eq!(reading.lipschitz_bound, 4.0);
    assert_eq!(reading.temperature_scaling, Some(0.25));
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.5, 0.0, -2.0] {
        let err = evaluate_lipschitz(&request(bad, None, 1)).unwrap_err();
        assert!(matches!(err, LipschitzError::Undetermined(_)), "layer_norms={bad} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_lipschitz(&request(2.5, None, 0)).unwrap_err();
    assert!(matches!(err, LipschitzError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调函数验有限性守卫。
    assert!(matches!(lipschitz_bound(f64::NAN), Err(LipschitzError::Undetermined(_))));
    assert!(matches!(lipschitz_bound(f64::INFINITY), Err(LipschitzError::Undetermined(_))));
}
