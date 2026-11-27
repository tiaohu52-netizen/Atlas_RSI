//! 因果干预 / 机制测量（X1 接入）。
//!
//! X1 的裁决是 `组件`：五个 operation 把 interchange / path patch 的闭式线性中介
//! 代数、中介分解、抽象忠实度与电路忠实度接成可调用端口。全部 `@effect=read`。
//!
//! 边界：本组件不加载模型、不执行前向/反向、不训练、不改权重。真实模型上的
//! interchange/path 干预前向 ⇒ `needs_backend`（缺 forward-with-patch 执行器）。
//! 三态语义如实映射：Missing → NeedsInput，Undetermined → Undetermined，
//! NeedsBackend → NeedsComponent。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_causal_effect::{evaluate_causal_effect, CausalEffectError, CausalEffectRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// 因果干预 / 机制测量组件（X1 接入；纯算术，不加载模型、不执行前向）。
pub struct CausalEffectComponents;

impl ComponentAdapter for CausalEffectComponents {
    fn component(&self) -> Component {
        Component {
            id: "causal_effect".into(),
            version: "1".into(),
            operations: vec![
                // X1 接入（裁决 `组件`）：L1 节点互换效应生产者，填 Y14 的 effect 端口。
                operation(
                    "causal_effect",
                    "patch_effect",
                    &[(
                        "request",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT_REQUEST,
                        "L1 身份八元组 + patch 声明 + 线性电路系数 + 控制参照/CI；不读 payload",
                    )],
                    (
                        "effect",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT,
                        "节点互换效应四元组读数（value/reference/uncertainty/provenance）",
                    ),
                    true,
                    None,
                ),
                // X1 接入：L1 路径特异效应（冻结其它下游路径）。
                operation(
                    "causal_effect",
                    "path_effect",
                    &[(
                        "request",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT_REQUEST,
                        "L1 身份八元组 + path patch 声明 + 线性电路系数 + 控制参照/CI；不读 payload",
                    )],
                    (
                        "path_effect",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT,
                        "路径特异效应四元组读数（冻结其它下游路径）",
                    ),
                    true,
                    None,
                ),
                // X1 接入：L2 中介分解 TE = NDE + NIE 的交互余项。
                operation(
                    "causal_effect",
                    "decompose",
                    &[(
                        "request",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT_REQUEST,
                        "效应三元组 total/direct/indirect + 交互容差；不读 payload",
                    )],
                    (
                        "residual",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT,
                        "交互余项 TE - NDE - NIE；线性/无交互不变量判定",
                    ),
                    true,
                    None,
                ),
                // X1 接入：L3 因果抽象忠实度 IIA。
                operation(
                    "causal_effect",
                    "abstraction_check",
                    &[(
                        "request",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT_REQUEST,
                        "低层对齐读数 + 高层因果模型读数 + 容差；不读 payload",
                    )],
                    (
                        "iia",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT,
                        "互换干预精度 IIA = mean[|Y_low - Y_high| <= tol]",
                    ),
                    true,
                    None,
                ),
                // X1 接入：L3 电路忠实度。
                operation(
                    "causal_effect",
                    "circuit_faithfulness",
                    &[(
                        "request",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT_REQUEST,
                        "full_effect + circuit_effect；不读 payload",
                    )],
                    (
                        "faithfulness",
                        atlas_causal_effect::SCHEMA_CAUSAL_EFFECT,
                        "电路忠实度 = circuit_effect / full_effect",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: atlas_causal_effect::NON_AUTHORITIES
                .iter()
                .map(|entry| (*entry).to_string())
                .collect(),
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 [`CausalEffectError`] 的三态语义映射到组件协议状态。
fn status_of(error: &CausalEffectError) -> ResultStatus {
    match error {
        CausalEffectError::Missing(_) => ResultStatus::NeedsInput,
        CausalEffectError::Undetermined(_) => ResultStatus::Undetermined,
        CausalEffectError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &CausalEffectError) -> &'static str {
    match error {
        CausalEffectError::Missing(_) => "causal_effect_input_missing",
        CausalEffectError::Undetermined(_) => "causal_effect_undetermined",
        CausalEffectError::NeedsBackend(_) => "causal_effect_backend_required",
    }
}

/// 把 [`CausalEffectError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: CausalEffectError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared patch/circuit/control/effects field or complete the forward-with-patch backend",
    )
}

/// Invoke one causal_effect operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let request = match parse::<CausalEffectRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    match evaluate_causal_effect(operation.id.as_str(), &request) {
        Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
        Err(error) => failure_of(operation, error),
    }
}
