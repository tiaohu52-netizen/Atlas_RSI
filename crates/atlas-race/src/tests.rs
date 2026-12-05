//! K64 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::race::*;

fn request(events: u32, locks: u32, n: u32) -> RaceRequest {
    serde_json::from_value(json!({
        "n": n, "events": events, "locks": locks
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_race(&request(10, 3, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["detection_complexity"].as_str(), Some("race_detection_complexity"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("race_detection_complexity").is_some(), "绑定的公式必须可解析");
    let formula_value = match lib
        .eval("race_detection_complexity", &[Value::Scalar(10.0), Value::Scalar(3.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("race_detection_complexity 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.detection_complexity, formula_value, "生产值必须来自公式求值器");
}

#[test]
fn complexity_matches_independent_oracle_across_points() {
    // 独立手算：事件数·锁集数的整数乘积逐点真值，不取自被测实现。
    for (events, locks, oracle) in [
        (10u32, 3u32, 30.0f64),
        (0, 5, 0.0),
        (7, 8, 56.0),
        (1, 1, 1.0),
        (100, 100, 10000.0),
        (12, 11, 132.0),
    ] {
        let reading = evaluate_race(&request(events, locks, 1)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.detection_complexity, oracle, "events={events} locks={locks}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_race(&request(10, 3, 0)).unwrap_err();
    assert!(matches!(err, RaceError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
