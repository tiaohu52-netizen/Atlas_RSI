//! Immutable model versions backed by the same store as Atlas task results.
//!
//! 本文件是契约面与模块装配：schema 标识、错误类型、载荷编解码入口，以及各职责
//! 子模块的公开重导出。实现按职责分在：
//! - manifest：版本清单与张量地址；
//! - edit：编辑计划的投影、落盘与复算校验；
//! - derive：从已存编辑派生候选（缩放 / 变异 / 交叉）；
//! - lineage：父子链遍历。

mod derive;
mod edit;
mod lineage;
mod manifest;
mod payload;
pub mod safetensors;
pub use payload::{bf16_quantize, bf16_to_f32, read_tensor, write_tensor, WeightDtype};

/// Schema identifier of a reference to a stored model manifest.
pub const SCHEMA_MODEL_REF: &str = "atlas.model_ref/1";
/// Schema identifier of the manifest of one immutable model version.
pub const SCHEMA_MODEL_VERSION: &str = "atlas.model_version/1";
/// Address of a tensor in one stored model version.
pub const SCHEMA_MODEL_TENSOR_REF: &str = "atlas.model_tensor_ref/1";
/// Request to resolve a tensor key in a stored model version.
pub const SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST: &str = "atlas.model_tensor_address_request/1";
/// Schema identifier of a request that edits one tensor of a stored version.
pub const SCHEMA_MODEL_EDIT_REQUEST: &str = "atlas.model_edit_request/2";
/// Stored inputs for replaying a version-bound edit.
pub const SCHEMA_MODEL_EDIT_PROGRAM: &str = "atlas.model_edit_program/1";
/// Schema identifier of the receipt an applied edit returns.
pub const SCHEMA_MODEL_EDIT_RESULT: &str = "atlas.model_edit_result/2";
/// Request to scale the applied edit of a stored child version.
pub const SCHEMA_MODEL_SCALE_EDIT_REQUEST: &str = "atlas.model_scale_edit_request/1";
/// Request to mutate the applied edit of a stored child version.
pub const SCHEMA_MODEL_MUTATE_REQUEST: &str = "atlas.model_mutate_request/1";
/// Request to recombine two applied edit programs sharing one parent.
pub const SCHEMA_MODEL_CROSSOVER_REQUEST: &str = "atlas.model_crossover_request/1";
/// Report of every manifest from a version chain's root to its leaf.
pub const SCHEMA_MODEL_LINEAGE_REPORT: &str = "atlas.model_lineage_report/1";
/// Schema identifier of measured input rows bound to a stored model and tensor.
pub const SCHEMA_MODEL_INPUT_ROWS: &str = "atlas.model_input_rows/1";

#[derive(Debug, thiserror::Error)]
/// Failures of model storage, import and edit operations.
pub enum ModelError {
    #[error(transparent)]
    /// Failure raised by the content-addressed store.
    Store(#[from] atlas_store::StoreError),
    #[error(transparent)]
    /// Filesystem failure while reading or writing tensor payloads.
    Io(#[from] std::io::Error),
    #[error(transparent)]
    /// Failure while encoding or decoding a stored JSON document.
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    /// Contract violation in a request or stored document, carrying the violated rule as text.
    Invalid(String),
    #[error("{0}")]
    /// The tensor payload lives in a dtype or source that no native codec serves.
    NeedsBackend(String),
}


pub use derive::{
    crossover_edit, mutate_edit, scale_edit, ModelCrossoverRequest, ModelMutationDirective,
    ModelMutateRequest, ModelScaleEditRequest,
};
pub use edit::{
    edit_model, verify_edit, AppliedEdit, MeasuredDrift, MeasuredInputRow, ModelEditProgram,
    ModelEditRequest, ModelEditResult, ModelInputRows,
};
pub use lineage::{model_lineage, ModelLineageReport};
pub use manifest::{
    address_tensor, ModelRef, ModelTensorAddressRequest, ModelTensorRef, ModelVersion,
};

#[cfg(test)]
mod tests;
