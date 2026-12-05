//! 模型版本清单与张量地址。
//!
//! 清单是内容寻址的不可变文档：版本以自身字节的摘要定名，因此父链天然无环。
//! 张量地址把「哪一个版本」与「清单里的哪一份张量元数据」绑在一起，
//! 使后续编辑只能落在同一个父版本、同一份张量字节上。

use std::collections::BTreeMap;

use atlas_core::{tensor::TensorRef, Digest};
use atlas_store::Store;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    AppliedEdit, ModelError, SCHEMA_MODEL_REF, SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
    SCHEMA_MODEL_TENSOR_REF, SCHEMA_MODEL_VERSION,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Content-addressed pointer to one stored model manifest.
pub struct ModelRef {
    /// Contract identifier; a reference resolves only when this carries the model reference schema.
    pub schema: String,
    /// Digest of the model manifest in the task's content-addressed store.
    pub digest: Digest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Immutable manifest of one model version: backend, configuration, tensor table, and the edit that produced it.
pub struct ModelVersion {
    /// Contract identifier; every manifest this crate writes carries the model version schema.
    pub schema: String,
    /// Backend-defined architecture and execution semantics.
    pub backend: String,
    /// Backend-defined architecture and execution configuration, stored verbatim.
    pub configuration: Value,
    /// Tensor table keyed by the backend's tensor name; each entry records shape, dtype and content digest.
    pub tensors: BTreeMap<String, TensorRef>,
    /// Reference to the version this manifest was derived from; absent at the root of a chain.
    pub parent: Option<ModelRef>,
    /// Receipt of the edit that produced this version; absent when the version was written directly.
    pub edit: Option<AppliedEdit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Address of one tensor inside a specific stored model version.
pub struct ModelTensorRef {
    /// Identifies a TensorRef as an address in a specific model version.
    pub schema: String,
    /// Immutable model version that owns this address.
    pub model: ModelRef,
    /// Exact tensor metadata and content digest from the model manifest.
    pub tensor: TensorRef,
}

impl ModelVersion {
    /// Store this manifest as a new content-addressed object and return the reference that finds it again.
    pub fn save(&self, store: &Store) -> Result<ModelRef, ModelError> {
        Ok(ModelRef {
            schema: SCHEMA_MODEL_REF.into(),
            digest: store.put_json(self)?,
        })
    }

    /// Load the manifest behind a reference after checking that the reference and the manifest carry the identifiers this crate expects.
    pub fn load(store: &Store, reference: &ModelRef) -> Result<Self, ModelError> {
        if reference.schema != SCHEMA_MODEL_REF {
            return Err(ModelError::Invalid(format!(
                "expected {SCHEMA_MODEL_REF}, got {}",
                reference.schema
            )));
        }
        let model: Self = store.get_json(&reference.digest)?;
        if model.schema != SCHEMA_MODEL_VERSION {
            return Err(ModelError::Invalid(format!(
                "{} is not a model version",
                reference.digest.0
            )));
        }
        Ok(model)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Request body asking for the address of one tensor key inside a stored version.
pub struct ModelTensorAddressRequest {
    /// Contract identifier; the address request is rejected unless it carries its own schema.
    pub schema: String,
    /// Tensor key as the manifest names it; an absent key is reported as an invalid request.
    pub key: String,
}

/// Resolve a tensor key inside a stored version into an address that records both the version and the tensor metadata.
pub fn address_tensor(
    store: &Store,
    model: &ModelRef,
    request: &ModelTensorAddressRequest,
) -> Result<ModelTensorRef, ModelError> {
    if request.schema != SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST}, got {}",
            request.schema
        )));
    }
    let version = ModelVersion::load(store, model)?;
    let tensor = version
        .tensors
        .get(&request.key)
        .cloned()
        .ok_or_else(|| ModelError::Invalid(format!("model has no tensor {}", request.key)))?;
    Ok(ModelTensorRef {
        schema: SCHEMA_MODEL_TENSOR_REF.into(),
        model: model.clone(),
        tensor,
    })
}

