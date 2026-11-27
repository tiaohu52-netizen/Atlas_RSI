//! K77 接入集成测试：`attention.sparse_attention_expressivity` 走 Catalog → adapter → atlas-sparseatt。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "attention.sparse_attention_expressivity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_sparseatt::SCHEMA_SPARSEATT_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 4, "sparsity": 2}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_sparseatt::SCHEMA_SPARSEATT);
    // 公式 `sparseatt_patterns` 用 exp(n·log2) 表达 2^n，对 n=4 得 15.999999999999998；按误差判定。
    assert!((output.value["pattern_count_bound"].as_f64().unwrap() - 16.0).abs() < 1e-9);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "sparsity": 2}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
