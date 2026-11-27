//! 投机解码测量（G3）：接受率剖面 / 草稿-目标分歧 / 窗口截断影响。
//!
//! 纯算术消费端：L1 读数由 worker/执行器产出，本组件只聚合与判定。
//! 阈值（如「接受率低于 X 不用草稿」）由调用方声明——Atlas 不替用户决定。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_specdecode::{
    evaluate_acceptance, evaluate_draft_divergence, evaluate_window_impact, AcceptanceReading,
    DraftDivergenceReading, WindowImpactReading,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 投机解码测量组件（G3 接入；纯算术）。
pub struct SpecdecodeComponents;

impl ComponentAdapter for SpecdecodeComponents {
    fn component(&self) -> Component {
        Component {
            id: "specdecode".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "specdecode",
                    "acceptance",
                    &[("readings", "atlas.acceptance_reading/1", "逐位置接受率读数（L1；draft_len 必须一致）")],
                    ("profile", atlas_specdecode::SCHEMA_ACCEPTANCE_PROFILE, "总体/逐位置接受率 + 平均接受 token 数 + 首个拒绝深度"),
                    true,
                    None,
                ),
                operation(
                    "specdecode",
                    "divergence",
                    &[("reading", "atlas.draft_divergence_reading/1", "草稿-目标逐位置分歧读数 + 调用方声明的单位")],
                    ("divergence", atlas_specdecode::SCHEMA_DRAFT_DIVERGENCE, "平均/最大分歧 + 单位"),
                    true,
                    None,
                ),
                operation(
                    "specdecode",
                    "window_impact",
                    &[("readings", "atlas.window_impact/1", "逐窗口接受率读数（L1）")],
                    ("impact", atlas_specdecode::SCHEMA_WINDOW_IMPACT, "窗口截断对草稿接受率的影响 + 单调性判定"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "loading model weights".into(),
                "executing forward passes".into(),
                "deciding whether speculative decoding is worthwhile (caller declares thresholds)".into(),
                "choosing the divergence unit".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "specdecode.acceptance" => (|| {
                let readings = parse::<Vec<AcceptanceReading>>(operation, inputs, "readings")?;
                evaluate_acceptance(&readings)
                    .map(|value| json!(value))
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "specdecode_error",
                        "readings",
                        error,
                        "bind consistent acceptance readings (same draft_len)",
                    ))
            })(),
            "specdecode.divergence" => (|| {
                let reading = parse::<DraftDivergenceReading>(operation, inputs, "reading")?;
                evaluate_draft_divergence(&reading)
                    .map(|value| json!(value))
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "specdecode_error",
                        "reading",
                        error,
                        "bind finite non-negative divergences with a declared unit",
                    ))
            })(),
            "specdecode.window_impact" => (|| {
                let readings = parse::<Vec<WindowImpactReading>>(operation, inputs, "readings")?;
                evaluate_window_impact(&readings)
                    .map(|value| json!(value))
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "specdecode_error",
                        "readings",
                        error,
                        "bind window readings with nonzero samples and acceptance in [0,1]",
                    ))
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown specdecode operation",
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
