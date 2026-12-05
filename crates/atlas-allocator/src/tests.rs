//! K61 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::allocator::*;

fn request(max_block: f64, min_block: f64, heap: f64, n: u32) -> AllocatorRequest {
    serde_json::from_value(json!({
        "n": n, "max_block": max_block, "min_block": min_block, "heap": heap
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_allocator(&request(8.0, 2.0, 100.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["fragmentation_bound"].as_str(), Some("allocator_fragmentation"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("allocator_fragmentation").is_some(), "绑定的公式必须可解析");
    let formula_bound = match lib.eval("allocator_fragmentation", &[Value::Scalar(8.0), Value::Scalar(2.0), Value::Scalar(100.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("allocator_fragmentation 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.fragmentation_bound, formula_bound, "生产值必须来自公式求值器");
}

#[test]
fn fragmentation_matches_independent_oracle_across_points() {
    // 独立手算闭式：bound = (max/min − 1)·heap；期望值逐点手算，不取自被测实现。
    // (8,2,100) → 3·100 = 300；(4,4,1000) → 0；(16,1,50) → 15·50 = 750；
    // (3,2,10) → 0.5·10 = 5；(1024,8,64) → 127·64 = 8128。
    for (max_block, min_block, heap, oracle) in [
        (8.0f64, 2.0f64, 100.0f64, 300.0f64),
        (4.0, 4.0, 1000.0, 0.0),
        (16.0, 1.0, 50.0, 750.0),
        (3.0, 2.0, 10.0, 5.0),
        (1024.0, 8.0, 64.0, 8128.0),
    ] {
        let reading = evaluate_allocator(&request(max_block, min_block, heap, 1)).unwrap();
        assert_eq!(reading.fragmentation_bound, oracle, "max={max_block}, min={min_block}, heap={heap}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_min in [0.0f64, -1.0] {
        let err = evaluate_allocator(&request(8.0, bad_min, 100.0, 1)).unwrap_err();
        assert!(matches!(err, AllocatorError::Undetermined(_)), "min_block={bad_min} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_allocator(&request(8.0, 2.0, 100.0, 0)).unwrap_err();
    assert!(matches!(err, AllocatorError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // 非有限值无法经 JSON 抵达（serde_json 映成 null）；直接构造请求/调函数验有限性守卫。
    let inf_max = AllocatorRequest { n: 1, max_block: f64::INFINITY, min_block: 2.0, heap: 100.0 };
    assert!(matches!(evaluate_allocator(&inf_max), Err(AllocatorError::Undetermined(_))));
    let inf_heap = AllocatorRequest { n: 1, max_block: 8.0, min_block: 2.0, heap: f64::INFINITY };
    assert!(matches!(evaluate_allocator(&inf_heap), Err(AllocatorError::Undetermined(_))));
    assert!(matches!(fragmentation_bound(f64::NAN, 2.0, 100.0), Err(AllocatorError::Undetermined(_))));
    assert!(matches!(fragmentation_bound(8.0, f64::NAN, 100.0), Err(AllocatorError::Undetermined(_))));
}
