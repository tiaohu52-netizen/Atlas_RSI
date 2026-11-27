//! K22 接入集成测试：`numeric.lattice_reduction` 走 Catalog → adapter → atlas-lll。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行格约化。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "numeric.lattice_reduction",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_lll::SCHEMA_LLL_REQUEST, value),
        )]),
    )
}

#[test]
fn lll_bounds_are_reported() {
    let result = invoke(json!({"n": 3}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_lll::SCHEMA_LLL);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["approximation_factor_bound"], 2.0);
    assert!(
        (output.value["orthogonality_defect_bound"].as_f64().unwrap()
            - 2.8284271247461903)
            .abs()
            < 1e-15
    );
}

#[test]
fn bkz_request_is_undetermined() {
    let result = invoke(json!({"n": 5, "request_bkz": true}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output
        .value["reason"]
        .as_str()
        .unwrap()
        .contains("bkz_heuristic_not_registered"));
}
