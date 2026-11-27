//! 见证候选搜索操作。只组装候选与读数；不执行前向、不做先验排序。

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_witness::{search, WitnessRequest, SCHEMA_REQUEST, SCHEMA_WITNESS_SET};
use serde_json::json;
use std::collections::BTreeMap;

/// 见证组件：只拥有候选搜索。
pub struct WitnessAdapter;

impl ComponentAdapter for WitnessAdapter {
    fn component(&self) -> Component {
        Component {
            id: "witness".into(),
            version: "1".into(),
            operations: vec![operation(
                "witness",
                "search",
                &[(
                    "request",
                    SCHEMA_REQUEST,
                    "change intent, declared probes (object/observable/falsifier/cost), budget and evidence provider declaration",
                )],
                (
                    "witness_set",
                    SCHEMA_WITNESS_SET,
                    "executable, reviewable witness candidates with known cost and falsifier; rejected declarations stay named",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "model execution",
                "training",
                "intervention",
                "inventing expected effect direction or magnitude",
                "ranking candidates by importance",
                "filling missing readings or costs with zero",
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "witness.search" => parse::<WitnessRequest>(operation, inputs, "request")
                .map(|request| json!(search(&request))),
            other => Err(crate::failure(
                operation,
                crate::ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 witness 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
