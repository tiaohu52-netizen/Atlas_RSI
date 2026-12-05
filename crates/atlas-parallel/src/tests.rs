//! K44 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::parallel::*;

fn request(work: f64, span: f64, p: u32, n: u32) -> ParallelRequest {
    serde_json::from_value(json!({"n": n, "work": work, "span": span, "p": p})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_parallel(&serde_json::from_value(json!({
        "n": 1, "work": 100.0, "span": 10.0, "p": 4,
        "serial_fraction": 0.1, "messages": 3.0, "words": 8.0
    })).unwrap()).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["work_span_time"].as_str(), Some("parallel_work_span"));
    assert_eq!(bindings["speedup"].as_str(), Some("parallel_speedup"));
    assert_eq!(bindings["amdahl_speedup"].as_str(), Some("parallel_amdahl"));
    assert_eq!(bindings["communication_volume"].as_str(), Some("parallel_communication"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in ["parallel_work_span", "parallel_speedup", "parallel_amdahl", "parallel_communication"] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let formula_time = match lib
        .eval("parallel_work_span", &[Value::Scalar(100.0), Value::Scalar(10.0), Value::Scalar(4.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("parallel_work_span 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.work_span_time, formula_time, "生产值必须来自公式求值器");
    let formula_speedup = match lib
        .eval("parallel_speedup", &[Value::Scalar(100.0), Value::Scalar(formula_time)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("parallel_speedup 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.speedup, formula_speedup, "加速比也必须来自公式求值器");
}

#[test]
fn closed_forms_match_independent_oracles_across_inputs() {
    for (work, span, p) in [(100.0f64, 10.0f64, 4u32), (64.0, 8.0, 2), (1.0, 1.0, 1), (250.0, 25.0, 8)] {
        let reading = evaluate_parallel(&serde_json::from_value(json!({
            "n": 1, "work": work, "span": span, "p": p,
            "serial_fraction": 0.25, "messages": 5.0, "words": 4.0
        })).unwrap()).unwrap();
        // 独立手算闭式真值，不取自被测实现
        let time_oracle = work / p as f64 + span;
        let f = 0.25f64;
        let amdahl_oracle = 1.0 / (f + (1.0 - f) / p as f64);
        assert_eq!(reading.work_span_time, time_oracle, "work={work} span={span} p={p}");
        assert_eq!(reading.speedup, work / time_oracle);
        assert_eq!(reading.amdahl_speedup, Some(amdahl_oracle));
        assert_eq!(reading.communication_volume, Some(20.0));
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn optional_readings_stay_absent_when_inputs_are_absent() {
    let reading = evaluate_parallel(&request(100.0, 10.0, 4, 1)).unwrap();
    assert_eq!(reading.amdahl_speedup, None);
    assert_eq!(reading.communication_volume, None);
    assert_eq!(reading.work_span_time, 35.0);
    assert_eq!(reading.speedup, 100.0 / 35.0);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_parallel(&request(-1.0, 10.0, 4, 1)).unwrap_err();
    assert!(matches!(err, ParallelError::Undetermined(_)), "work<0 应 undetermined，得 {err:?}");
    let err = evaluate_parallel(&request(100.0, -1.0, 4, 1)).unwrap_err();
    assert!(matches!(err, ParallelError::Undetermined(_)), "span<0 应 undetermined，得 {err:?}");
    let err = evaluate_parallel(&request(100.0, 10.0, 0, 1)).unwrap_err();
    assert!(matches!(err, ParallelError::Undetermined(_)), "p=0 应 undetermined，得 {err:?}");
    let err = evaluate_parallel(&request(100.0, 10.0, 4, 0)).unwrap_err();
    assert!(matches!(err, ParallelError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    let bad_f = serde_json::from_value::<ParallelRequest>(json!({
        "n": 1, "work": 100.0, "span": 10.0, "p": 4, "serial_fraction": 1.5
    })).unwrap();
    assert!(matches!(evaluate_parallel(&bad_f), Err(ParallelError::Undetermined(_))));
    // T = 0 时加速比没有定义：公式拒绝除零 ⇒ undetermined，不是 NaN 读数。
    let degenerate = evaluate_parallel(&request(0.0, 0.0, 4, 1));
    assert!(matches!(degenerate, Err(ParallelError::Undetermined(_))), "work=span=0 应 undetermined，得 {degenerate:?}");
}
