//! K59 接入集成测试：`structure.symbolic_execution` 走 Catalog → adapter → atlas-symexec。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.symbolic_execution",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_symexec::SCHEMA_SYMEXEC_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "branches": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_symexec::SCHEMA_SYMEXEC);
    // 公式 `symexec_paths` 用 exp(·log2) 表达 2^分支数，对 4 分支得 15.999999999999998；按误差判定。
    assert!((output.value["path_count_bound"].as_f64().unwrap() - 16.0).abs() < 1e-9);}

#[test]
fn honest_path_is_undetermined() {
    // `n = 0` 是规模缺失，validate 产出 Undetermined（不是补 0）。
    let result = invoke(json!({"n": 0, "branches": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
