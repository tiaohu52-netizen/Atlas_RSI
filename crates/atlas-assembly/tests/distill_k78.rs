//! K78 接入集成测试：`learning.distillation_error` 走 Catalog → adapter → atlas-distill。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.distillation_error",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_distill::SCHEMA_DISTILL_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "teacher_error": 0.15, "student_error": 0.15}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_distill::SCHEMA_DISTILL);
    assert_eq!(output.value["total_error"], 0.3);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "teacher_error": 0.15, "student_error": 0.15}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
