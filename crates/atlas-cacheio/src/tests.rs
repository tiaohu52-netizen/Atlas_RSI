//! K45 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::cacheio::*;

fn request(n: u32, m: f64, b: f64) -> CacheIoRequest {
    serde_json::from_value(json!({
        "n": n, "m": m, "b": b
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_cacheio(&request(8, 16.0, 2.0)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["matmul_io"].as_str(), Some("cacheio_matmul"));
    assert_eq!(bindings["scan_io"].as_str(), Some("cacheio_scan"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("cacheio_matmul").is_some(), "绑定的公式必须可解析");
    assert!(lib.get("cacheio_scan").is_some(), "绑定的公式必须可解析");
    let formula_matmul = match lib
        .eval("cacheio_matmul", &[Value::Scalar(8.0), Value::Scalar(16.0), Value::Scalar(2.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("cacheio_matmul 应返回标量，得到 {other:?}"),
    };
    let formula_scan = match lib
        .eval("cacheio_scan", &[Value::Scalar(8.0), Value::Scalar(2.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("cacheio_scan 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.matmul_io, formula_matmul, "生产值必须来自公式求值器");
    assert_eq!(reading.scan_io, formula_scan, "生产值必须来自公式求值器");
}

#[test]
fn io_counts_match_independent_oracle_across_points() {
    // 独立手算：n³/(√M·B) 与 N/B，逐点先算立方与平方根再作商，不取自被测实现。
    for (n, m, b, matmul_oracle, scan_oracle) in [
        (1u32, 1.0f64, 1.0f64, 1.0, 1.0),      // 1/(1·1)；1/1
        (2, 1.0, 0.5, 16.0, 4.0),              // 8/(1·0.5)；2/0.5
        (4, 4.0, 1.0, 32.0, 4.0),              // 64/(2·1)；4/1
        (8, 16.0, 2.0, 64.0, 4.0),             // 512/(4·2)；8/2
        (16, 64.0, 4.0, 128.0, 4.0),           // 4096/(8·4)；16/4
        (32, 256.0, 8.0, 256.0, 4.0),          // 32768/(16·8)；32/8
    ] {
        let reading = evaluate_cacheio(&request(n, m, b)).unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        assert_eq!(reading.matmul_io, matmul_oracle, "n={n} m={m} b={b}");
        assert_eq!(reading.scan_io, scan_oracle, "n={n} b={b}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for (m, b) in [(0.0, 2.0), (-1.0, 2.0), (16.0, 0.0), (16.0, -2.0)] {
        let err = evaluate_cacheio(&request(8, m, b)).unwrap_err();
        assert!(matches!(err, CacheIoError::Undetermined(_)), "m={m} b={b} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_cacheio(&request(0, 16.0, 2.0)).unwrap_err();
    assert!(matches!(err, CacheIoError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // NaN/Inf 无法经 JSON 抵达（serde_json 映成 null）；直接调函数验有限性守卫。
    assert!(matches!(matmul_io(8, f64::NAN, 2.0), Err(CacheIoError::Undetermined(_))));
    assert!(matches!(matmul_io(8, 16.0, f64::INFINITY), Err(CacheIoError::Undetermined(_))));
    assert!(matches!(scan_io(8, f64::NAN), Err(CacheIoError::Undetermined(_))));
    assert!(matches!(scan_io(8, 0.0), Err(CacheIoError::Undetermined(_))));
}
