//! K15 接入集成测试：`lowrank.tensor_rank` 走 Catalog → adapter → atlas-tensorrank。
//!
//! 断言的是手算闭式值与 no-go 语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不计算张量秩。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "lowrank.tensor_rank",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_tensorrank::SCHEMA_TENSORRANK_REQUEST, value),
        )]),
    )
}

#[test]
fn bounds_and_nogo_semantics() {
    let result = invoke(json!({"dims": [2, 3, 4]}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_tensorrank::SCHEMA_TENSORRANK);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["cp_rank_upper_bound"], 6);
    assert_eq!(output.value["eckart_young_optimal"], false);
    assert_eq!(output.value["tensor_rank_nphard"], true);

    let result = invoke(json!({"dims": [2, 3, 4], "request_cp_rank": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("tensor_rank_nphard"));
}
