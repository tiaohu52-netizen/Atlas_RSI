//! 任务级答案规范化与比较操作。规范化规则是输入数据，组件不含任务名分支。

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_task::{
    canonicalize, compare, CanonicalizeRequest, CompareRequest, SCHEMA_ANSWER, SCHEMA_COMPARE_REQUEST,
    SCHEMA_COMPARISON, SCHEMA_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 任务答案组件：只拥有规范化与比较。
pub struct TaskAdapter;

impl ComponentAdapter for TaskAdapter {
    fn component(&self) -> Component {
        Component {
            id: "task".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "task",
                    "canonicalize",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "task, raw output, declared normalization rule and optional evidence",
                    )],
                    (
                        "answer",
                        SCHEMA_ANSWER,
                        "canonical answer set with ambiguity and applied steps; raw output preserved",
                    ),
                    true,
                    None,
                ),
                operation(
                    "task",
                    "compare",
                    &[(
                        "request",
                        SCHEMA_COMPARE_REQUEST,
                        "two canonical answers from the same task and normalization rule",
                    )],
                    (
                        "comparison",
                        SCHEMA_COMPARISON,
                        "same / different / incomparable / undetermined; never silently aligns",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution",
                "training",
                "intervention",
                "semantic understanding",
                "forcing one answer when several are legal",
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
            "task.canonicalize" => parse::<CanonicalizeRequest>(operation, inputs, "request")
                .map(|request| json!(canonicalize(&request))),
            "task.compare" => parse::<CompareRequest>(operation, inputs, "request")
                .map(|request| json!(compare(&request))),
            other => Err(crate::failure(
                operation,
                crate::ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 task 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
