//! K49 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::netflow::*;

fn request(maxflow: f64, mincut: f64, n: u32) -> NetflowRequest {
    serde_json::from_value(json!({
        "n": n, "maxflow": maxflow, "mincut": mincut
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_netflow(&request(10.0, 7.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["duality_gap"].as_str(), Some("netflow_duality_gap"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("netflow_duality_gap").is_some(), "绑定的公式必须可解析");
    let formula_gap = match lib.eval("netflow_duality_gap", &[Value::Scalar(10.0), Value::Scalar(7.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("netflow_duality_gap 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.duality_gap, formula_gap, "生产值必须来自公式求值器");
}

#[test]
fn duality_gap_matches_independent_oracle_across_capacities() {
    for (maxflow, mincut) in [(5.0, 5.0), (10.0, 7.0), (7.0, 10.0), (0.0, 0.0), (2.5, 1.25)] {
        let reading = evaluate_netflow(&request(maxflow, mincut, 1)).unwrap();
        let oracle = maxflow - mincut; // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.duality_gap, oracle, "maxflow={maxflow} mincut={mincut}");
        assert_eq!(reading.duality_holds, oracle.abs() < 1e-12, "maxflow={maxflow} mincut={mincut}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_netflow(&request(5.0, 5.0, 0)).unwrap_err();
    assert!(matches!(err, NetflowError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调 duality_gap 验有限性守卫。
    assert!(matches!(duality_gap(f64::NAN, 1.0), Err(NetflowError::Undetermined(_))));
    assert!(matches!(duality_gap(1.0, f64::INFINITY), Err(NetflowError::Undetermined(_))));
    // 两个有限容量但差溢出为非有限：求值器守住，如实 undetermined，不把 Inf 当读数。
    assert!(matches!(duality_gap(1e308, -1e308), Err(NetflowError::Undetermined(_))));
}
