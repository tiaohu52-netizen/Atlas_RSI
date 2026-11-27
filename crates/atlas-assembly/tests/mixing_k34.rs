//! K34 接入集成测试：`uncertainty.mixing_time` 走 Catalog → adapter → atlas-mixing。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行 MCMC 采样。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "uncertainty.mixing_time",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_mixing::SCHEMA_MIXING_REQUEST, value),
        )]),
    )
}

#[test]
fn mixing_laws_are_reported() {
    let result = invoke(json!({"lambda2": 0.5, "conductance": 0.5, "pi_min": 0.01}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_mixing::SCHEMA_MIXING);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["spectral_gap"], 0.5);
    assert!((output.value["mixing_time_bound"].as_f64().unwrap() - 18.420680743952367).abs() < 1e-12);
    assert_eq!(output.value["controlled"], true);
}

#[test]
fn non_positive_gap_is_undetermined() {
    let result = invoke(json!({"lambda2": 1.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert_eq!(output.value["controlled"], false);
}
