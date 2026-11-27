//! 稀疏特征字典（X9 裁决接入）。
//!
//! X9 的裁决是 `组件`：对象是「给定激活与声明的稀疏字典，编码 / 字典健康度 /
//! 特征编辑效应 / planted 方向匹配能否纯算术给出，并如实标记不可识别边界」。
//! 本 adapter 把两份 kind 接成四个可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件**不训练 SAE、不加载模型、不执行前向/反向、不采集 L2 激活**。
//! 激活、字典、码、读出、planted 真值全部由调用方注入。缺这些后端 ⇒ `needs_backend`。
//! 高 R² / 低 L0 不等于特征识别；`feature_effect` 只是声明线性读出下的算术，
//! 不是模型因果（真实因果核验归 X1 的 do-witness 边）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_sparse_features::sparse_features::{
    evaluate_dictionary_metrics, evaluate_encode, evaluate_feature_effect, evaluate_identify,
    SparseFeaturesError, SparseFeaturesRequest,
};
use atlas_sparse_features::{SCHEMA_SPARSE_FEATURES, SCHEMA_SPARSE_FEATURES_REQUEST};
use serde_json::json;
use std::collections::BTreeMap;

/// 稀疏特征字典组件（X9 接入；纯算术，不训练 SAE、不加载模型、不执行前向）。
pub struct SparseFeaturesComponents;

impl ComponentAdapter for SparseFeaturesComponents {
    fn component(&self) -> Component {
        Component {
            id: "sparse_features".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "sparse_features",
                    "encode",
                    &[(
                        "request",
                        SCHEMA_SPARSE_FEATURES_REQUEST,
                        "activations + declared encoder/decoder + optional threshold; this crate does not train an SAE or collect activations",
                    )],
                    (
                        "reading",
                        SCHEMA_SPARSE_FEATURES,
                        "codes + support + reconstruction + R^2; dimension mismatch => incomparable; constant observations => r2 undefined",
                    ),
                    true,
                    None,
                ),
                operation(
                    "sparse_features",
                    "dictionary_metrics",
                    &[(
                        "request",
                        SCHEMA_SPARSE_FEATURES_REQUEST,
                        "activations + codes + decoder + explicit threshold; dictionary health only, no external labels",
                    )],
                    (
                        "reading",
                        SCHEMA_SPARSE_FEATURES,
                        "r2 / mean_L0 / dead_features / coherence; constant data or a zero atom => undetermined",
                    ),
                    true,
                    None,
                ),
                operation(
                    "sparse_features",
                    "feature_effect",
                    &[(
                        "request",
                        SCHEMA_SPARSE_FEATURES_REQUEST,
                        "declared readout weights + selected atom + explicit delta; code-edit arithmetic, not a causal estimate",
                    )],
                    (
                        "reading",
                        SCHEMA_SPARSE_FEATURES,
                        "delta_y = delta * (w . atom) under the declared linear readout; no readout => needs_backend",
                    ),
                    true,
                    None,
                ),
                operation(
                    "sparse_features",
                    "identify",
                    &[(
                        "request",
                        SCHEMA_SPARSE_FEATURES_REQUEST,
                        "learned atoms + planted atoms; direction-only matching; no planted truth => undetermined",
                    )],
                    (
                        "reading",
                        SCHEMA_SPARSE_FEATURES,
                        "per-planted best |cos| with the matched learned atom; scale/permutation/coherence remain unresolved",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "training or updating an SAE or any model".into(),
                "loading model weights or executing forward/backward".into(),
                "collecting L2 activations".into(),
                "claiming a learned atom is a unique model mechanism".into(),
                "calling reconstruction success feature identification".into(),
                "treating a code edit as a causal effect without an X1 do-witness".into(),
                "hiding scale/permutation/coherence ambiguity".into(),
                "upgrading synthetic-only to real_evidence".into(),
            ],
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

/// 把三态语义映射到组件协议状态。
fn status_of(error: &SparseFeaturesError) -> ResultStatus {
    match error {
        SparseFeaturesError::Missing(_) => ResultStatus::NeedsInput,
        SparseFeaturesError::Undetermined(_) => ResultStatus::Undetermined,
        SparseFeaturesError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &SparseFeaturesError) -> &'static str {
    match error {
        SparseFeaturesError::Missing(_) => "sparse_features_input_missing",
        SparseFeaturesError::Undetermined(_) => "sparse_features_undetermined",
        SparseFeaturesError::NeedsBackend(_) => "sparse_features_backend_required",
    }
}

/// 把 [`SparseFeaturesError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: SparseFeaturesError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared activations/dictionary/codes/readout/planted field or complete the named backend",
    )
}

/// 解析请求（四个 operation 共用一份请求端口）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<SparseFeaturesRequest, OperationResult> {
    parse::<SparseFeaturesRequest>(operation, inputs, "request")
}

/// Invoke one sparse_features operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "sparse_features.encode" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_encode(&request) {
                Ok(reading) => crate::adapters::adapter::ready(operation, json!(reading), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "sparse_features.dictionary_metrics" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_dictionary_metrics(&request) {
                Ok(reading) => crate::adapters::adapter::ready(operation, json!(reading), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "sparse_features.feature_effect" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_feature_effect(&request) {
                Ok(reading) => crate::adapters::adapter::ready(operation, json!(reading), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "sparse_features.identify" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_identify(&request) {
                Ok(reading) => crate::adapters::adapter::ready(operation, json!(reading), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown sparse_features operation {}", operation.id),
            "use a declared sparse_features operation",
        ),
    }
}
