//! K12 接入集成测试：`lowrank.randnla` 走 Catalog → adapter → atlas-randnla。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不构造矩阵。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "lowrank.randnla",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_randnla::SCHEMA_RANDNLA_BOUND_REQUEST, value),
        )]),
    )
}

#[test]
fn hmt_bound_and_deterministic_reference_are_both_reported() {
    let result = invoke(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0],
        "k": 2, "oversampling": 6, "power_iterations": 2,
        "jl_epsilon": 0.1, "jl_dim": 100, "jl_constant": 1.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_randnla::SCHEMA_RANDNLA_BOUND);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    // 确定性 Eckart–Young 尾部 = sqrt(2² + 1²) = sqrt(5)。
    assert!((output.value["deterministic_bound"].as_f64().unwrap() - 5.0f64.sqrt()).abs() < 1e-15);
    // HMT 界 = sqrt(1 + 2/5)·sqrt(5) = sqrt(7)。
    assert!((output.value["hmt_bound"].as_f64().unwrap() - 7.0f64.sqrt()).abs() < 1e-15);
    // price = sqrt(1.4)。
    assert!((output.value["price_of_randomness"].as_f64().unwrap() - 1.4f64.sqrt()).abs() < 1e-15);
    // 谱间隙因子 (2/3)^4 = 16/81。
    assert!(
        (output.value["power_iteration_factor"].as_f64().unwrap() - 16.0 / 81.0).abs() < 1e-15,
        "{output:#?}"
    );
    // JL 失败概率 2/e。
    assert!(
        (output.value["jl_failure_probability"].as_f64().unwrap() - 2.0 * (-1.0f64).exp()).abs()
            < 1e-15,
        "{output:#?}"
    );
}

#[test]
fn missing_optional_jl_parameters_do_not_break_the_main_reading() {
    let result = invoke(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0], "k": 2, "oversampling": 6
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert!(output.value["jl_failure_probability"].is_null());
    assert!(output.value["power_iteration_factor"].is_null());
}

#[test]
fn undetermined_paths_are_honest() {
    // p=1 ⇒ HMT 无定义。
    let result = invoke(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0], "k": 2, "oversampling": 1
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(
        result
            .issues
            .iter()
            .any(|issue| issue.message.contains("oversampling_too_small")),
        "必须点名 oversampling_too_small：{result:#?}"
    );

    // 谱长 = k ⇒ 无尾部。
    let result = invoke(json!({
        "singular_values": [4.0, 3.0], "k": 2, "oversampling": 4
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("no_tail")));

    // k=0 ⇒ 无意义。
    let result = invoke(json!({
        "singular_values": [4.0, 3.0, 2.0], "k": 0, "oversampling": 4
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("k_zero")));

    // 负奇异值 ⇒ 契约违例。
    let result = invoke(json!({
        "singular_values": [4.0, -1.0, 2.0], "k": 1, "oversampling": 4
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("sigma_invalid")));
}

#[test]
fn the_two_estimators_are_not_merged() {
    // 建边四条件之 4：HMT 概率界与确定性 Eckart–Young 界并列给出，不是同一估计量。
    let result = invoke(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0], "k": 2, "oversampling": 2
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    let deterministic = output.value["deterministic_bound"].as_f64().unwrap();
    let probabilistic = output.value["hmt_bound"].as_f64().unwrap();
    assert!(probabilistic > deterministic, "{output:#?}");
    assert!(
        (probabilistic / deterministic - 3.0f64.sqrt()).abs() < 1e-15,
        "{output:#?}"
    );
}
