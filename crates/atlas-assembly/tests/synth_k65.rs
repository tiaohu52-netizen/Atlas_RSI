//! K65 接入集成测试：`structure.program_synthesis` 走 Catalog → adapter → atlas-synth。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.program_synthesis",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_synth::SCHEMA_SYNTH_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "bits": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_synth::SCHEMA_SYNTH);
    // 公式 `synth_search_space` 用 exp(·log2) 表达 2^bits，对 4 bit 得 15.999999999999998；按误差判定。
    assert!((output.value["search_space"].as_f64().unwrap() - 16.0).abs() < 1e-9);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "bits": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
