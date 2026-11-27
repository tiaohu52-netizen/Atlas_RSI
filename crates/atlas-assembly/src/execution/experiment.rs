//! 实验设计与预注册复核操作。本适配器不执行模型，也不做显著性裁定。

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_experiment::{
    review, ExecutionSet, ExperimentDefinition, ExperimentPlan, SCHEMA_DEFINITION,
    SCHEMA_EXECUTION, SCHEMA_PLAN, SCHEMA_REVIEW,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 实验组件：只拥有计划与协议复核，不拥有执行。
pub struct ExperimentAdapter;

impl ComponentAdapter for ExperimentAdapter {
    fn component(&self) -> Component {
        Component {
            id: "experiment".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "experiment",
                    "define",
                    &[(
                        "definition",
                        SCHEMA_DEFINITION,
                        "candidate explanations, access mode, splits, arms, negative controls, sample plan and criteria",
                    )],
                    (
                        "plan",
                        SCHEMA_PLAN,
                        "normalized preregistration plan; execution stays not_started",
                    ),
                    true,
                    None,
                ),
                operation(
                    "experiment",
                    "plan",
                    &[(
                        "definition",
                        SCHEMA_DEFINITION,
                        "same definition, validated for preregistration completeness",
                    )],
                    (
                        "plan",
                        SCHEMA_PLAN,
                        "plan with invalid / needs_backend / defined status and named issues",
                    ),
                    true,
                    None,
                ),
                operation(
                    "experiment",
                    "review",
                    &[
                        (
                            "plan",
                            SCHEMA_PLAN,
                            "preregistered plan produced before execution",
                        ),
                        (
                            "execution",
                            SCHEMA_EXECUTION,
                            "executed records and reported statistics",
                        ),
                    ],
                    (
                        "review",
                        SCHEMA_REVIEW,
                        "protocol conformance checks; conclusion stays undetermined",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution",
                "training",
                "intervention",
                "statistical significance ruling",
                "auto-upgrading protocol conformance to a conclusion",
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
            "experiment.define" => parse::<ExperimentDefinition>(operation, inputs, "definition")
                .map(|definition| json!(definition.define())),
            "experiment.plan" => parse::<ExperimentDefinition>(operation, inputs, "definition")
                .map(|definition| json!(ExperimentPlan::plan(definition))),
            "experiment.review" => (|| {
                let plan = parse::<ExperimentPlan>(operation, inputs, "plan")?;
                let execution = parse::<ExecutionSet>(operation, inputs, "execution")?;
                Ok(json!(review(&plan, &execution)))
            })(),
            other => Err(crate::failure(
                operation,
                crate::ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 experiment 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
