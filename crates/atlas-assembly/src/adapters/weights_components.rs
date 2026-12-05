//! Weight-container structure declaration: the datafied name-pattern matcher.
//!
//! This adapter exposes `atlas-weights` — the transitional component that holds the
//! tensor-name pattern table and the within-layer merge rules as **data**
//! (`crates/atlas-weights/data/weight_structure_rules.json`). The Rust side is a
//! generic matcher: no family branches, no operator list.
//!
//! Boundary (why this is not the structure route): GGUF/safetensors containers carry
//! no compute graph, so the dataflow route (`torch.fx` → `atlas.model_graph/1` →
//! `structure.pattern.match`) cannot read a container index. This operation answers
//! the container-level question only — which layers, which roles, how many
//! parameters — from index facts alone.
//!
//! Input discipline: the port takes `atlas.weight_index/1` (tensor names, shapes and
//! flat metadata). **No tensor payload is read here**; decoding stays with the
//! caller. Lifecycle: when the dataflow route covers weight containers, this crate
//! and its data file retire together.

use crate::adapters::adapter::{
    failed as failure_message, failure, operation, operation_with_optional, parse, serialize,
    with_constraints, ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_weights::{evaluate_spectrum, resolve_weight_structure, SpectralRequest, WeightIndex};
use atlas_weights::spectrum::SpectralError;
use serde_json::Value;
use std::collections::BTreeMap;

/// Weight-container structure component (transitional; data-driven matcher).
pub struct WeightsComponents;

impl ComponentAdapter for WeightsComponents {
    fn component(&self) -> Component {
        Component {
            id: "weights".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "weights",
                    "structure",
                    &[(
                        "index",
                        atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
                        "container index facts (tensor names, shapes, flat metadata); no payload",
                    )],
                    (
                        "structure",
                        atlas_weights::schema::SCHEMA_WEIGHT_STRUCTURE,
                        "layers, roles, layer-type distribution and parameters",
                    ),
                    true,
                    None,
                ),
                // request ∨ (merge_analysis ∧ select): without an explicit matrix,
                // neither a merge result nor a tensor selector alone supplies one.
                with_constraints(
                    operation_with_optional(
                        "weights",
                        "spectrum",
                        &[],
                        &[
                            ("request", atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM_REQUEST, "显式矩阵数值和形状；不会从 weight_index 推造 payload"),
                            ("merge_analysis", atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_RESULT, "merge.analyze 产物；task delta 张量按 select 声明提取"),
                            ("select", atlas_weights::schema::SCHEMA_MERGE_SPECTRUM_SELECT, "要取谱的 task id 与张量 key（显式选择，不猜）"),
                        ],
                        ("spectrum", atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM, "谱值和派生量；输入矩阵来自调用方显式测量"),
                        true,
                        None,
                    ),
                    &[
                        ("at_least_one", &["request", "merge_analysis"]),
                        ("at_least_one", &["request", "select"]),
                    ],
                ),
                operation(
                    "weights",
                    "discover",
                    &[(
                        "index",
                        atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
                        "tensor names are locators; shape and repetition provide candidate evidence",
                    )],
                    (
                        "discovery",
                        atlas_weights::schema::SCHEMA_WEIGHT_DISCOVERY,
                        "family-independent repeated shape and scale-pair candidates",
                    ),
                    true,
                    None,
                ),
                operation(
                    "weights",
                    "edit",
                    &[(
                        "request",
                        atlas_weights::schema::SCHEMA_WEIGHT_EDIT_REQUEST,
                        "父矩阵 + 方向×α 编辑序列 + 保留约束 + 显式容差；不读工件 payload",
                    )],
                    (
                        "result",
                        atlas_weights::schema::SCHEMA_WEIGHT_EDIT_RESULT,
                        "编辑后矩阵 + 漂移证书 + 逆程序；authority=proposal，写回由调用方执行",
                    ),
                    true,
                    None,
                ),
                operation(
                    "weights",
                    "address",
                    &[(
                        "request",
                        atlas_weights::schema::SCHEMA_WEIGHT_ADDRESS_REQUEST,
                        "容器索引 + 可选种植真值指针与可识别性证书摘要",
                    )],
                    (
                        "book",
                        atlas_weights::schema::SCHEMA_WEIGHT_ADDRESS_BOOK,
                        "可编辑方向清单：坐标、编辑资格、真值背书；缺证据记 undetermined/missing",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "substituting an HF config for the container's own metadata".into(),
                "writing edited weights back to artifacts".into(),
                "confirming direction semantics without L2 measurement".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// Invoke the weight-structure operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let result: Result<Value, OperationResult> = match operation.id.as_str() {
        "weights.structure" => (|| {
            let index = parse::<WeightIndex>(operation, inputs, "index")?;
            serialize(resolve_weight_structure(&index))
        })(),
        "weights.discover" => (|| {
            let index = parse::<WeightIndex>(operation, inputs, "index")?;
            serialize(atlas_weights::discover_weight_structure(&index))
        })(),
        "weights.spectrum" => {
            // E11：request 显式给出时走既有路径；否则从 merge_analysis 产物按
            // select 声明提取 task delta 张量装配谱请求（不猜 task、不猜 key）。
            let request = if let Some(value) = inputs.get("request") {
                match serde_json::from_value::<SpectralRequest>(value.value.clone()) {
                    Ok(request) => request,
                    Err(error) => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "request",
                            error.to_string(),
                            "supply evidence matching the port schema",
                        )
                    }
                }
            } else if let Some(merge_value) = inputs.get("merge_analysis") {
                let select: atlas_weights::MergeSpectrumSelect =
                    match inputs.get("select") {
                        Some(value) => match serde_json::from_value(value.value.clone()) {
                            Ok(select) => select,
                            Err(error) => {
                                return failure(
                                    operation,
                                    crate::ResultStatus::Error,
                                    "invalid_input",
                                    "select",
                                    error.to_string(),
                                    "declare task_id + tensor_key alongside the merge artifact",
                                )
                            }
                        },
                        None => {
                            return failure(
                                operation,
                                crate::ResultStatus::NeedsInput,
                                "needs_input",
                                "select",
                                "merge_analysis 已绑定但缺 `select`：取哪个 task 的哪条张量是调用方声明，不猜",
                                "bind atlas.merge_spectrum_select/1（task_id + tensor_key）",
                            )
                        }
                    };
                let task_vectors = match merge_value.value.get("task_vectors") {
                    Some(task_vectors) => task_vectors,
                    None => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "merge_analysis.task_vectors",
                            "merge 产物没有 task_vectors（可能没有任何 task delta）",
                            "bind a merge.analyze output with task_vectors",
                        )
                    }
                };
                let mut found = None;
                if let Some(tasks) = task_vectors.as_array() {
                    for task in tasks {
                        if task.get("id").and_then(|id| id.as_str()) == Some(&select.task_id) {
                            found = Some(task);
                            break;
                        }
                    }
                }
                let task = match found {
                    Some(task) => task,
                    None => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "select.task_id",
                            format!("merge 产物里没有 task `{}`", select.task_id),
                            "bind a select naming an existing task",
                        )
                    }
                };
                let tensor = match task
                    .get("tensors")
                    .and_then(|tensors| tensors.get(&select.tensor_key))
                {
                    Some(tensor) => tensor,
                    None => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "select.tensor_key",
                            format!("task `{}` 里没有张量 `{}`", select.task_id, select.tensor_key),
                            "bind a select naming an existing tensor key",
                        )
                    }
                };
                let shape: Vec<usize> = match tensor.get("shape").and_then(|shape| {
                    serde_json::from_value::<Vec<usize>>(shape.clone()).ok()
                }) {
                    Some(shape) => shape,
                    None => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "select.tensor_key",
                            "张量 shape 不是 usize 数组",
                            "bind a merge artifact with declared shapes",
                        )
                    }
                };
                let values: Vec<f64> = match tensor.get("values").and_then(|values| {
                    serde_json::from_value::<Vec<f64>>(values.clone()).ok()
                }) {
                    Some(values) => values,
                    None => {
                        return failure(
                            operation,
                            crate::ResultStatus::Error,
                            "invalid_input",
                            "select.tensor_key",
                            "张量 values 不是 f64 数组",
                            "bind a merge artifact with dense values",
                        )
                    }
                };
                let (rows, cols) = if shape.len() == 2 {
                    (shape[0], shape[1])
                } else if shape.len() == 1 {
                    (shape[0], 1)
                } else {
                    return failure(
                        operation,
                        crate::ResultStatus::Error,
                        "invalid_matrix_shape",
                        "select.tensor_key",
                        format!("合并 delta 张量秩 {} 不是 1/2 维（谱分解只吃矩阵/向量）", shape.len()),
                        "select a 1-D or 2-D delta tensor",
                    );
                };
                SpectralRequest {
                    matrix: values,
                    rows,
                    cols,
                    relative_tolerance: select.relative_tolerance,
                    entropy_floor: select.entropy_floor,
                    top_k: select.top_k,
                }
            } else {
                return failure(
                    operation,
                    crate::ResultStatus::NeedsInput,
                    "needs_input",
                    "request",
                    "missing `request`（也没有 merge_analysis+select 组合）",
                    "bind `request` 或链上 merge.analyze + select",
                );
            };
            return match evaluate_spectrum(&request) {
                Ok(result) => crate::adapters::adapter::ready(operation, serde_json::json!(result), inputs),
                Err(SpectralError::NeedsBackend { rows, cols }) => failure(
                    operation,
                    crate::ResultStatus::NeedsComponent,
                    "spectrum_backend_required",
                    "request.shape",
                    format!("explicit SVD backend required for {rows}x{cols} matrix"),
                    "register or bind a declared SVD backend for this shape",
                ),
                Err(SpectralError::Shape) => failure(operation, crate::ResultStatus::Error, "invalid_matrix_shape", "request.matrix", "matrix dimensions do not match values", "supply a non-empty row-major matrix with matching shape"),
                Err(SpectralError::NonFinite) => failure(operation, crate::ResultStatus::Error, "invalid_spectral_input", "request", "matrix or numeric caliber is invalid/non-finite", "supply finite values and explicit positive tolerances"),
                Err(SpectralError::NotConverged { rows, cols }) => failure(
                    operation,
                    crate::ResultStatus::Undetermined,
                    "spectrum_not_converged",
                    "request.shape",
                    format!("single-sided Jacobi did not converge within 60 sweeps for {rows}x{cols} matrix"),
                    "rescale the matrix, reduce the short side, or declare a numerical backend",
                ),
            };
        }
        "weights.edit" => (|| {
            let request = parse::<atlas_weights::WeightEditRequest>(operation, inputs, "request")?;
            match atlas_weights::evaluate_edit_program(&request) {
                Ok(result) => serialize(result),
                Err(error) => Err(failure(
                    operation,
                    crate::ResultStatus::Error,
                    &format!("edit_{}", error.kind),
                    "request",
                    error.detail,
                    "supply a well-formed edit program: matching shapes, finite values, correct parent digest",
                )),
            }
        })(),
        "weights.address" => (|| {
            let request = parse::<atlas_weights::AddressBookRequest>(operation, inputs, "request")?;
            serialize(atlas_weights::compile_address_book(&request))
        })(),
        _ => return failure_message(operation, "unknown weights operation"),
    };
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}
