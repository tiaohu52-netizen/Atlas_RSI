//! K57 接入集成测试：`structure.rewriting` 走 Catalog → adapter → atlas-rewrite。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "structure.rewriting",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_rewrite::SCHEMA_REWRITE_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "rules": 4, "terminating": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_rewrite::SCHEMA_REWRITE);
    assert_eq!(output.value["critical_pairs_bound"], 16.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "rules": 4, "terminating": true}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
