//! K30 接入集成测试：`cost.fmm` 走 Catalog → adapter → atlas-fmm。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 N 体求和。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.fmm",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_fmm::SCHEMA_FMM_REQUEST, value),
        )]),
    )
}

#[test]
fn fmm_orders_are_reported() {
    let result = invoke(json!({"n": 100}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_fmm::SCHEMA_FMM);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["direct_flops_order"], 10000.0);
    assert_eq!(output.value["fmm_flops_order"], 100.0);
}

#[test]
fn non_contractive_ratio_is_undetermined() {
    let result = invoke(json!({"n": 100, "expansion_order": 3, "scale_ratio": 1.5}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result
        .issues
        .iter()
        .any(|issue| issue.message.contains("scale_ratio_not_contractive")));
}
