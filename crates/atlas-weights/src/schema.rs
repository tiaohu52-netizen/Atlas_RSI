//! 权重容器契约的 JSON Schema 生成（`schema` feature 打开时编译；默认打开）。
//!
//! 两个 kind 都由本 crate 的真实类型生成：`weight_index` 是 operation 的输入端口
//! （[`crate::WeightIndex`]，容器索引级事实），`weight_structure` 是输出产物
//! （[`crate::WeightStructure`]）。规则数据文件不是 wire 契约（它是引擎的数据），不注册。

use schemars::schema_for;
use serde_json::Value;

use crate::model::safetensors::{
    ImportRequest, ModelArtifact, SCHEMA_MODEL_ARTIFACT, SCHEMA_MODEL_IMPORT_REQUEST,
};
use crate::model::{
    ModelCrossoverRequest, ModelEditProgram, ModelEditRequest, ModelEditResult, ModelInputRows,
    ModelLineageReport, ModelMutateRequest, ModelRef, ModelScaleEditRequest,
    ModelTensorAddressRequest, ModelTensorRef, ModelVersion, SCHEMA_MODEL_CROSSOVER_REQUEST,
    SCHEMA_MODEL_EDIT_PROGRAM, SCHEMA_MODEL_EDIT_REQUEST, SCHEMA_MODEL_EDIT_RESULT,
    SCHEMA_MODEL_INPUT_ROWS, SCHEMA_MODEL_LINEAGE_REPORT, SCHEMA_MODEL_MUTATE_REQUEST,
    SCHEMA_MODEL_REF, SCHEMA_MODEL_SCALE_EDIT_REQUEST, SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
    SCHEMA_MODEL_TENSOR_REF, SCHEMA_MODEL_VERSION,
};
use crate::{
    BudgetRequest, BudgetResult, PruningRequest, PruningResult, QuantizationRequest,
    QuantizationResult, SpectralRequest, SpectralResult, WeightDiscovery, WeightIndex,
    WeightStructure,
};

/// 输入端口：容器索引的 schema 标识。
pub const SCHEMA_WEIGHT_INDEX: &str = "atlas.weight_index/1";
/// 输出产物：结构声明的 schema 标识。
pub const SCHEMA_WEIGHT_STRUCTURE: &str = "atlas.weight_structure/1";
/// 输出产物：无家族注册的数学结构候选。
pub const SCHEMA_WEIGHT_DISCOVERY: &str = "atlas.weight_discovery/1";
/// Explicit matrix spectrum request.
pub const SCHEMA_WEIGHT_SPECTRUM_REQUEST: &str = "atlas.weight_spectrum_request/1";
/// Explicit matrix spectrum result.
pub const SCHEMA_WEIGHT_SPECTRUM: &str = "atlas.weight_spectrum/1";

/// E11 接线：merge.analyze 产物里取哪个 task 的哪条 delta 张量做谱（显式选择）。
pub const SCHEMA_MERGE_SPECTRUM_SELECT: &str = "atlas.merge_spectrum_select/1";
/// Explicit quantized-code input request.
pub const SCHEMA_WEIGHT_QUANTIZATION_REQUEST: &str = "atlas.weight_quantization_request/1";
/// Explicit dequantization and error report.
pub const SCHEMA_WEIGHT_QUANTIZATION: &str = "atlas.weight_quantization/1";
/// Explicit caller-supplied pruning request.
pub const SCHEMA_WEIGHT_PRUNING_REQUEST: &str = "atlas.weight_pruning_request/1";
/// Storage diagnostics and score-ranked pruning candidates.
pub const SCHEMA_WEIGHT_PRUNING: &str = "atlas.weight_pruning/1";
/// Explicit tensor metadata budget request.
pub const SCHEMA_WEIGHT_BUDGET_REQUEST: &str = "atlas.weight_budget_request/1";
/// Storage, logical, activation and route-gated budget report.
pub const SCHEMA_WEIGHT_BUDGET: &str = "atlas.weight_budget/1";
/// 权重编辑程序请求：父矩阵 + 方向×α 编辑序列 + 保留约束 + 数值口径。
pub const SCHEMA_WEIGHT_EDIT_REQUEST: &str = "atlas.weight_edit_request/1";
/// 权重编辑求值结果（authority=proposal）：编辑后矩阵 + 漂移证书 + 逆程序。
pub const SCHEMA_WEIGHT_EDIT_RESULT: &str = "atlas.weight_edit_result/1";
/// 可回滚编辑程序（逆程序与跨任务引用共用形状）。
pub const SCHEMA_WEIGHT_EDIT_PROGRAM: &str = "atlas.weight_edit_program/1";
/// 独立漂移证书产物（供 atlas check 单独消费）。
pub const SCHEMA_WEIGHT_EDIT_DRIFT: &str = "atlas.weight_edit_drift/1";
/// 寻址请求：容器索引 + 可选真值指针与可识别性摘要。
pub const SCHEMA_WEIGHT_ADDRESS_REQUEST: &str = "atlas.weight_address_request/1";
/// 可编辑方向清单（权重空间编程的符号表）。
pub const SCHEMA_WEIGHT_ADDRESS_BOOK: &str = "atlas.weight_address_book/1";

/// Schema ID for selected quantization freeze configuration (`atlas.quantization_selection/1`).
pub const SCHEMA_QUANTIZATION_SELECTION: &str = "atlas.quantization_selection/1";
/// Schema ID for quantization holdout audit (`atlas.quantization_audit/1`).
pub const SCHEMA_QUANTIZATION_AUDIT: &str = "atlas.quantization_audit/1";
/// Schema ID for single-arm quantization attribution (`atlas.quant_attribution_arm/1`).
pub const SCHEMA_QUANT_ATTRIBUTION_ARM: &str = "atlas.quant_attribution_arm/1";
/// Schema ID for paired quantization attribution comparison (`atlas.quant_attribution_comparison/1`).
pub const SCHEMA_QUANT_ATTRIBUTION_COMPARISON: &str = "atlas.quant_attribution_comparison/1";
/// Schema ID for vocabulary logit observation port (`atlas.vocabulary_logits/1`).
pub const SCHEMA_VOCABULARY_LOGITS: &str = "atlas.vocabulary_logits/1";

/// Selected quantization freeze configuration (`atlas.quantization_selection/1`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct QuantizationSelection {
    /// Contract schema ID (`atlas.quantization_selection/1`).
    pub schema: String,
    /// Frozen module quantization parameters.
    #[serde(default)]
    pub freeze: std::collections::BTreeMap<String, serde_json::Value>,
    /// Additional panel metrics.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Quantization audit, attribution, or logit carrier payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct WeightsWorkerPayload {
    /// Contract schema ID.
    pub schema: String,
    /// Payload fields.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// 可导出的权重容器契约 kind。
pub const SCHEMA_KINDS: [&str; 37] = [
    "quantization_selection",
    "quantization_audit",
    "quant_attribution_arm",
    "quant_attribution_comparison",
    "vocabulary_logits",
    "weight_index",
    "weight_structure",
    "weight_discovery",
    "weight_spectrum_request",
    "weight_spectrum",
    "merge_spectrum_select",
    "weight_quantization_request",
    "weight_quantization",
    "weight_pruning_request",
    "weight_pruning",
    "weight_budget_request",
    "weight_budget",
    "weight_edit_request",
    "weight_edit_result",
    "weight_edit_program",
    "weight_edit_drift",
    "weight_address_request",
    "weight_address_book",
    "model_ref",
    "model_version",
    "model_tensor_ref",
    "model_tensor_address_request",
    "model_edit_request",
    "model_edit_program",
    "model_edit_result",
    "model_scale_edit_request",
    "model_mutate_request",
    "model_crossover_request",
    "model_lineage_report",
    "model_input_rows",
    "model_import_request",
    "model_artifact",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 37] = [
    ("quantization_selection", SCHEMA_QUANTIZATION_SELECTION),
    ("quantization_audit", SCHEMA_QUANTIZATION_AUDIT),
    ("quant_attribution_arm", SCHEMA_QUANT_ATTRIBUTION_ARM),
    (
        "quant_attribution_comparison",
        SCHEMA_QUANT_ATTRIBUTION_COMPARISON,
    ),
    ("vocabulary_logits", SCHEMA_VOCABULARY_LOGITS),
    ("weight_index", SCHEMA_WEIGHT_INDEX),
    ("weight_structure", SCHEMA_WEIGHT_STRUCTURE),
    ("weight_discovery", SCHEMA_WEIGHT_DISCOVERY),
    ("weight_spectrum_request", SCHEMA_WEIGHT_SPECTRUM_REQUEST),
    ("weight_spectrum", SCHEMA_WEIGHT_SPECTRUM),
    ("merge_spectrum_select", SCHEMA_MERGE_SPECTRUM_SELECT),
    (
        "weight_quantization_request",
        SCHEMA_WEIGHT_QUANTIZATION_REQUEST,
    ),
    ("weight_quantization", SCHEMA_WEIGHT_QUANTIZATION),
    ("weight_pruning_request", SCHEMA_WEIGHT_PRUNING_REQUEST),
    ("weight_pruning", SCHEMA_WEIGHT_PRUNING),
    ("weight_budget_request", SCHEMA_WEIGHT_BUDGET_REQUEST),
    ("weight_budget", SCHEMA_WEIGHT_BUDGET),
    ("weight_edit_request", SCHEMA_WEIGHT_EDIT_REQUEST),
    ("weight_edit_result", SCHEMA_WEIGHT_EDIT_RESULT),
    ("weight_edit_program", SCHEMA_WEIGHT_EDIT_PROGRAM),
    ("weight_edit_drift", SCHEMA_WEIGHT_EDIT_DRIFT),
    ("weight_address_request", SCHEMA_WEIGHT_ADDRESS_REQUEST),
    ("weight_address_book", SCHEMA_WEIGHT_ADDRESS_BOOK),
    ("model_ref", SCHEMA_MODEL_REF),
    ("model_version", SCHEMA_MODEL_VERSION),
    ("model_tensor_ref", SCHEMA_MODEL_TENSOR_REF),
    (
        "model_tensor_address_request",
        SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
    ),
    ("model_edit_request", SCHEMA_MODEL_EDIT_REQUEST),
    ("model_edit_program", SCHEMA_MODEL_EDIT_PROGRAM),
    ("model_edit_result", SCHEMA_MODEL_EDIT_RESULT),
    ("model_scale_edit_request", SCHEMA_MODEL_SCALE_EDIT_REQUEST),
    ("model_mutate_request", SCHEMA_MODEL_MUTATE_REQUEST),
    ("model_crossover_request", SCHEMA_MODEL_CROSSOVER_REQUEST),
    ("model_lineage_report", SCHEMA_MODEL_LINEAGE_REPORT),
    ("model_input_rows", SCHEMA_MODEL_INPUT_ROWS),
    ("model_import_request", SCHEMA_MODEL_IMPORT_REQUEST),
    ("model_artifact", SCHEMA_MODEL_ARTIFACT),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "quantization_selection" => schema_for!(QuantizationSelection),
        "quantization_audit"
        | "quant_attribution_arm"
        | "quant_attribution_comparison"
        | "vocabulary_logits" => schema_for!(WeightsWorkerPayload),
        "weight_index" => schema_for!(WeightIndex),
        "weight_structure" => schema_for!(WeightStructure),
        "weight_discovery" => schema_for!(WeightDiscovery),
        "weight_spectrum_request" => schema_for!(SpectralRequest),
        "weight_spectrum" => schema_for!(SpectralResult),
        "merge_spectrum_select" => schema_for!(crate::merge_spectrum_select::MergeSpectrumSelect),
        "weight_quantization_request" => schema_for!(QuantizationRequest),
        "weight_quantization" => schema_for!(QuantizationResult),
        "weight_pruning_request" => schema_for!(PruningRequest),
        "weight_pruning" => schema_for!(PruningResult),
        "weight_budget_request" => schema_for!(BudgetRequest),
        "weight_budget" => schema_for!(BudgetResult),
        "weight_edit_request" => schema_for!(crate::edit::WeightEditRequest),
        "weight_edit_result" => schema_for!(crate::edit::WeightEditResult),
        "weight_edit_program" => schema_for!(crate::edit::WeightEditProgram),
        "weight_edit_drift" => schema_for!(crate::edit::WeightEditDrift),
        "weight_address_request" => schema_for!(crate::address::AddressBookRequest),
        "weight_address_book" => schema_for!(crate::address::WeightAddressBook),
        "model_ref" => schema_for!(ModelRef),
        "model_version" => schema_for!(ModelVersion),
        "model_tensor_ref" => schema_for!(ModelTensorRef),
        "model_tensor_address_request" => schema_for!(ModelTensorAddressRequest),
        "model_edit_request" => schema_for!(ModelEditRequest),
        "model_edit_program" => schema_for!(ModelEditProgram),
        "model_edit_result" => schema_for!(ModelEditResult),
        "model_scale_edit_request" => schema_for!(ModelScaleEditRequest),
        "model_mutate_request" => schema_for!(ModelMutateRequest),
        "model_crossover_request" => schema_for!(ModelCrossoverRequest),
        "model_lineage_report" => schema_for!(ModelLineageReport),
        "model_input_rows" => schema_for!(ModelInputRows),
        "model_import_request" => schema_for!(ImportRequest),
        "model_artifact" => schema_for!(ModelArtifact),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("weight schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
