//! K25 接入集成测试：`compute.pde_stability` 走 Catalog → adapter → atlas-pdestab。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行离散格式。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.pde_stability",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_pdestab::SCHEMA_PDESTAB_REQUEST, value),
        )]),
    )
}

#[test]
fn stability_and_cfl_are_reported() {
    let result = invoke(json!({
        "amplification_max": 1.0, "wave_speed": 1.0, "dt": 0.1, "dx": 1.0,
        "consistent": true
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_pdestab::SCHEMA_PDESTAB);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["von_neumann_stable"], true);
    assert_eq!(output.value["cfl_number"], 0.1);
    assert_eq!(output.value["convergent"], true);
}

#[test]
fn unstable_and_cfl_violation_are_undetermined() {
    let result = invoke(json!({"amplification_max": 1.5}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");

    let result = invoke(
        json!({"amplification_max": 1.0, "wave_speed": 1.0, "dt": 0.2, "dx": 0.1}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["cfl_satisfied"], false);
}
