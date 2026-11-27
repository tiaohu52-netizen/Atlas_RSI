//! 残差组合交互测量（P2）：多模块沿深度/管线组合的非加性残差读数。
//!
//! Loop-MoE 实验的核心发现：两个 LoRA expert 沿深度双 pass 时 NLL 爆炸——
//! 残差组合是非加性的。本组件把这种非加性作为一等读数：
//! 四臂交互项（y_AB − y_A − y_B + y_0）+ 可加性判定。
//!
//! 边界：纯算术；不加载模型、不执行前向；四臂读数由 worker 的组合调度产出。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_composition::{evaluate_interaction, CompositionArms, CompositionTopology};
use serde_json::json;
use std::collections::BTreeMap;

/// 残差组合交互组件（P2 接入；纯算术）。
pub struct CompositionComponents;

impl ComponentAdapter for CompositionComponents {
    fn component(&self) -> Component {
        Component {
            id: "composition".into(),
            version: "1".into(),
            operations: vec![
                // pair / tolerance 是调用方声明端口（不是算子硬编码）：
                // pair 命名要交互的臂对，tolerance 声明可加性阈值。
                operation(
                    "composition",
                    "interaction",
                    &[
                        ("arms", atlas_composition::SCHEMA_COMPOSITION_REQUEST, "四臂读数（base / A / B / AB）+ 臂描述符"),
                        ("pair", "atlas.value.string/1", "要交互的臂对，如 `a×b`（调用方声明，不猜）"),
                        ("tolerance", "atlas.value.number/1", "可加性容差（调用方声明，不写死阈值）"),
                    ],
                    ("reading", atlas_composition::SCHEMA_COMPOSITION_READING, "逐位置非加性交互项 + 可加性判定"),
                    true,
                    None,
                ),
                operation(
                    "composition",
                    "topology",
                    &[("topology", atlas_composition::SCHEMA_COMPOSITION_TOPOLOGY, "组合拓扑声明（层级 / 管线）")],
                    ("validated", "atlas.composition_topology/1", "校验后的拓扑（原样回传；违例具名拒绝）"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "loading model weights".into(),
                "executing forward passes".into(),
                "training".into(),
                "declaring the tolerance (caller decides additivity threshold)".into(),
                "producing a routing verdict".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "composition.interaction" => (|| {
                let arms = parse::<CompositionArms>(operation, inputs, "arms")?;
                let pair = parse::<String>(operation, inputs, "pair")?;
                let parts: Vec<&str> = pair.split('×').collect();
                if parts.len() != 2 {
                    return Err(failure(
                        operation,
                        ResultStatus::Error,
                        "invalid_input",
                        "pair",
                        format!("pair `{pair}` 不是 `a×b` 形式"),
                        "declare pair as `module_a×module_b`",
                    ));
                }
                let tolerance = parse::<f64>(operation, inputs, "tolerance")?;
                evaluate_interaction(&arms, (parts[0], parts[1]), tolerance)
                    .map(|value| json!(value))
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "composition_error",
                        "arms",
                        error,
                        "bind consistent four-arm readings (base / A / B / AB)",
                    ))
            })(),
            "composition.topology" => (|| {
                let topology = parse::<CompositionTopology>(operation, inputs, "topology")?;
                let violations = atlas_composition::topology_violations(&topology);
                if !violations.is_empty() {
                    return Err(failure(
                        operation,
                        ResultStatus::Error,
                        "invalid_topology",
                        "topology",
                        violations.join("; "),
                        "declare nonempty sequence with valid expert / module / alpha",
                    ));
                }
                Ok(json!(topology))
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown composition operation",
                    "use a declared operation",
                )
            }
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(result) => result,
        }
    }
}
