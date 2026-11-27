//! K29 接入集成测试：`cost.ad` 走 Catalog → adapter → atlas-adcost。
//!
//! 断言的是手算闭式值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行前向/反向。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "cost.ad",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_adcost::SCHEMA_ADCOST_REQUEST, value),
        )]),
    )
}

#[test]
fn reverse_mode_bound_and_full_jacobian_costs() {
    let result = invoke(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0, 3.0], "n_inputs": 2, "n_outputs": 1,
        "n_levels": 16, "checkpointing": "optimal", "word_size_bytes": 8.0
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_adcost::SCHEMA_ADCOST);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert_eq!(output.value["forward_flops"], 6.0);
    assert_eq!(output.value["reverse_flops_bound"], 24.0);
    assert_eq!(output.value["reverse_over_forward_factor"], 4.0);
    assert_eq!(output.value["full_jacobian_forward_flops"], 12.0);
    assert_eq!(output.value["full_jacobian_reverse_flops"], 24.0);
    assert_eq!(output.value["optimal_mode"], "reverse");
    assert_eq!(output.value["checkpointing"], "optimal");
    assert_eq!(output.value["memory_words_no_checkpoint"], 3.0);
    assert_eq!(output.value["memory_words_optimal_checkpoint"], 8.0);
    assert_eq!(output.value["checkpoint_time_factor"], 2.0);
    assert_eq!(output.value["reverse_tape_io_words"], 6.0);
    assert_eq!(output.value["reverse_tape_io_bytes"], 48.0);
}

#[test]
fn mode_selection_follows_the_cost_comparison() {
    // 4·n_outputs = 4 < n_inputs = 10 ⇒ 前向更廉。
    let result = invoke(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0, 3.0], "n_inputs": 10, "n_outputs": 1
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["optimal_mode"], "forward", "{output:#?}");
    assert_eq!(output.value["checkpointing"], "none");
    assert!(output.value["memory_words_optimal_checkpoint"].is_null());
}

#[test]
fn undetermined_paths_are_honest() {
    // 代价长度与算子数不符。
    let result = invoke(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("op_count_mismatch")));

    // 未知 checkpointing 策略。
    let result = invoke(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1,
        "checkpointing": "revolve_binary"
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("unknown_checkpointing")));

    // 负代价。
    let result = invoke(json!({
        "n_ops": 2, "op_costs": [1.0, -2.0], "n_inputs": 2, "n_outputs": 1
    }));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues.iter().any(|issue| issue.message.contains("negative_op_cost")));
}

#[test]
fn estimator_is_not_mixed_with_k5() {
    // 建边四条件之 4：AD 模式代价与 K5 的单算子代价分列。
    let result = invoke(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1
    }));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["provenance"]["estimator"], "ad_mode_cost");
}
