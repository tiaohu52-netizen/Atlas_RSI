//! K19 接入集成测试：`cost.multigrid` 走 Catalog → adapter → atlas-mg。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行多重网格循环。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.multigrid",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_mg::SCHEMA_MG_REQUEST, value),
        )]),
    )
}

#[test]
fn two_grid_bound_and_cycle_orders() {
    let result = invoke(json!({"n": 8, "smoothing_constant": 2.0, "kappa": 10.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_mg::SCHEMA_MG);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["two_grid_factor_bound"], 0.95);
    assert_eq!(output.value["v_cycle_order"], 8.0);
}

#[test]
fn smoother_divergence_is_undetermined() {
    let result = invoke(
        json!({"n": 8, "smoothing_constant": 2.0, "kappa": 10.0, "smoother_factor": 1.2}),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["smoothing"], false);
}
