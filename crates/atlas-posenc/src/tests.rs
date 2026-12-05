//! K70 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::posenc::*;

fn request(dimensions: u32, frequencies: u32, n: u32) -> PosEncRequest {
    serde_json::from_value(json!({
        "n": n, "dimensions": dimensions, "frequencies": frequencies
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_posenc(&request(8, 8, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["independent_frequencies"].as_str(), Some("posenc_independent_frequencies"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("posenc_independent_frequencies").is_some(), "绑定的公式必须可解析");
    let formula_freq = match lib.eval("posenc_independent_frequencies", &[Value::Scalar(8.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("posenc_independent_frequencies 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.independent_frequencies, formula_freq, "生产值必须来自公式求值器");
}

#[test]
fn independent_frequencies_matches_independent_oracle_across_dimensions() {
    for dimensions in [1u32, 8, 16, 64, 100] {
        let reading = evaluate_posenc(&request(dimensions, dimensions, 1)).unwrap();
        let oracle = dimensions as f64; // 独立手算闭式真值（等价类大小＝维数），不取自被测实现
        assert_eq!(reading.independent_frequencies, oracle, "dimensions={dimensions}");
        assert!(reading.aliasing_free, "frequencies==dimensions 应无混叠");
        assert_eq!(reading.status, "ready");
    }
    // frequencies > dimensions ⇒ 混叠。
    let reading = evaluate_posenc(&request(8, 9, 1)).unwrap();
    assert!(!reading.aliasing_free);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_posenc(&request(8, 8, 0)).unwrap_err();
    assert!(matches!(err, PosEncError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
