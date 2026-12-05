//! Import and export packed tensor files through the native model version store.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek};
use std::path::PathBuf;

use atlas_core::{tensor::TensorRef, Digest};
use atlas_store::Store;
use serde::{Deserialize, Serialize};

use super::{payload::STORE_SOURCE, ModelError, ModelRef, ModelVersion, SCHEMA_MODEL_VERSION};

const BACKEND: &str = "safetensors";
/// Schema identifier of a request that imports one safetensors file as a stored model version.
pub const SCHEMA_MODEL_IMPORT_REQUEST: &str = "atlas.model_import_request/1";
/// Schema identifier of the receipt an import returns.
pub const SCHEMA_MODEL_ARTIFACT: &str = "atlas.model_artifact/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Request to import a single local safetensors file.
pub struct ImportRequest {
    /// Contract identifier; the import request schema this module accepts.
    pub schema: String,
    /// A single local safetensors file.
    pub path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Receipt of an imported safetensors file: the stored version, its format, digest and byte size.
pub struct ModelArtifact {
    /// Contract identifier; the artifact schema.
    pub schema: String,
    /// Stored model version produced by the import.
    pub model: ModelRef,
    /// Container format tag of the imported file.
    pub format: String,
    /// Content digest of the imported file bytes.
    pub digest: Digest,
    /// Path the source file was read from.
    pub path: PathBuf,
    /// Size of the imported file in bytes.
    pub bytes: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct Header {
    #[serde(rename = "__metadata__", default)]
    metadata: BTreeMap<String, String>,
    #[serde(flatten)]
    tensors: BTreeMap<String, Entry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Copy tensor bytes into the content-addressed store. A container alone declares no forward graph.
pub fn import(store: &Store, request: &ImportRequest) -> Result<ModelRef, ModelError> {
    let mut file = File::open(&request.path)?;
    let header: Header = serde_json::from_value(crate::read_safetensors_header(&mut file)?)?;
    let payload_len = file
        .metadata()?
        .len()
        .checked_sub(file.stream_position()?)
        .ok_or_else(|| ModelError::Invalid("safetensors file ended before its payload".into()))?;
    let mut ordered: Vec<_> = header.tensors.into_iter().collect();
    ordered.sort_by_key(|(_, entry)| entry.data_offsets);
    let mut end = 0;
    for (key, entry) in &ordered {
        let count = byte_count(&entry.shape, element_width(&entry.dtype)?)?;
        if entry.data_offsets[0] != end || end.checked_add(count) != Some(entry.data_offsets[1]) {
            return Err(ModelError::Invalid(format!(
                "safetensors byte range disagrees with {key}'s shape and dtype"
            )));
        }
        end = entry.data_offsets[1];
    }
    if end != payload_len {
        return Err(ModelError::Invalid(
            "safetensors header does not index the entire payload".into(),
        ));
    }
    let mut tensors = BTreeMap::new();
    for (key, entry) in ordered {
        let [start, end] = entry.data_offsets;
        let count =
            usize::try_from(end - start).map_err(|error| ModelError::Invalid(error.to_string()))?;
        let mut payload = vec![0; count];
        file.read_exact(&mut payload)?;
        let tensor = TensorRef {
            source: STORE_SOURCE.into(),
            key: key.clone(),
            shape: entry.shape,
            dtype: entry.dtype.to_ascii_lowercase(),
            frame: format!("{BACKEND}/{key}"),
            digest: store.put_bytes(&payload)?.0,
            unit: None,
            meta: Default::default(),
        };
        tensors.insert(key, tensor);
    }
    ModelVersion {
        schema: SCHEMA_MODEL_VERSION.into(),
        backend: BACKEND.into(),
        configuration: serde_json::to_value(header.metadata)?,
        tensors,
        parent: None,
        edit: None,
    }
    .save(store)
}

/// Save a new safetensors file as a store object; returns its content identity and path.
pub fn export(store: &Store, reference: &ModelRef) -> Result<ModelArtifact, ModelError> {
    let model = ModelVersion::load(store, reference)?;
    let metadata = if model.backend == BACKEND {
        serde_json::from_value(model.configuration)?
    } else {
        BTreeMap::new()
    };
    let mut tensors = model
        .tensors
        .values()
        .map(|tensor| {
            let dtype = tensor.dtype.to_ascii_uppercase();
            Ok((element_width(&dtype)?, dtype, tensor))
        })
        .collect::<Result<Vec<_>, ModelError>>()?;
    tensors.sort_by_key(|(width, _, tensor)| (std::cmp::Reverse(*width), tensor.key.as_str()));
    let mut entries = BTreeMap::new();
    let mut offset = 0u64;
    for (width, dtype, tensor) in &tensors {
        if tensor.source != STORE_SOURCE {
            return Err(ModelError::NeedsBackend(format!(
                "{} has no native reader",
                tensor.source
            )));
        }
        let count = byte_count(&tensor.shape, *width)?;
        let end = offset
            .checked_add(count)
            .ok_or_else(|| ModelError::Invalid("safetensors payload size overflow".into()))?;
        entries.insert(
            tensor.key.clone(),
            Entry {
                dtype: dtype.clone(),
                shape: tensor.shape.clone(),
                data_offsets: [offset, end],
            },
        );
        offset = end;
    }
    let header = Header {
        metadata,
        tensors: entries,
    };
    let mut encoded = serde_json::to_vec(&header)?;
    encoded.resize((encoded.len() + 7) & !7, b' ');
    let mut file = (encoded.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&encoded);
    for (_, _, tensor) in tensors {
        let bytes = store.get_bytes(&Digest(tensor.digest.clone()))?;
        let [start, end] = header.tensors[&tensor.key].data_offsets;
        if end - start != bytes.len() as u64 {
            return Err(ModelError::Invalid(format!(
                "stored payload length disagrees with {}",
                tensor.key
            )));
        }
        file.extend_from_slice(&bytes);
    }
    let digest = store.put_bytes(&file)?;
    Ok(ModelArtifact {
        schema: SCHEMA_MODEL_ARTIFACT.into(),
        model: reference.clone(),
        format: BACKEND.into(),
        path: store.object_path(&digest)?,
        digest,
        bytes: file.len(),
    })
}

fn byte_count(shape: &[u64], width: u64) -> Result<u64, ModelError> {
    shape
        .iter()
        .try_fold(width, |count, axis| count.checked_mul(*axis))
        .ok_or_else(|| {
            ModelError::Invalid(format!("tensor shape exceeds the address space: {shape:?}"))
        })
}

fn element_width(dtype: &str) -> Result<u64, ModelError> {
    match dtype {
        "F64" | "I64" | "U64" => Ok(8),
        "F32" | "I32" | "U32" => Ok(4),
        "F16" | "BF16" | "I16" | "U16" => Ok(2),
        "BOOL" | "I8" | "U8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
        _ => Err(ModelError::NeedsBackend(format!(
            "no native safetensors codec for {dtype}"
        ))),
    }
}

#[cfg(test)]
mod tests;
