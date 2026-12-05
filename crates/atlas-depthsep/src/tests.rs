//! K75 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::depthsep::*;

fn request(depth: u32, width: u32, n: u32) -> DepthSepRequest {
    serde_json::from_value(json!({
        "n": n, "depth": depth, "width": width
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_depthsep(&request(2, 16, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["advantage"].as_str(), Some("depthsep_advantage"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("depthsep_advantage").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib.eval("depthsep_advantage", &[Value::Scalar(2.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("depthsep_advantage 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.advantage, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn advantage_matches_independent_oracle_across_depths() {
    // 独立手算的 e^d 真值（e = 2.718281828459045235360287471352662497757…），不取自被测实现。
    for (depth, oracle) in [
        (0u32, 1.0),
        (1, 2.718_281_828_459_045_235_4),
        (2, 7.389_056_098_930_650_227_2),
        (3, 20.085_536_923_187_667_740_9),
        (4, 54.598_150_033_144_239_078_1),
        (10, 22026.465_794_806_716_517_0),
    ] {
        let reading = evaluate_depthsep(&request(depth, 16, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let got = reading.advantage;
        assert!(
            (got - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "depth={depth}: got {got}, 手算 oracle {oracle}"
        );
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_depthsep(&request(2, 16, 0)).unwrap_err();
    assert!(matches!(err, DepthSepError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // exp(1000) 溢出 f64：求值器如实拒绝非有限结果，不得把 Inf 当读数，也不回退手写值。
    let err = evaluate_depthsep(&request(1000, 16, 1)).unwrap_err();
    assert!(matches!(err, DepthSepError::Undetermined(_)), "depth=1000 应 undetermined，得 {err:?}");
    assert!(matches!(advantage(1000), Err(DepthSepError::Undetermined(_))));
}
