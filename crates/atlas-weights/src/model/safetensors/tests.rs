use super::*;
use crate::edit::{RankOneTerm, WeightEdit};
use crate::model::{
    edit_model, read_tensor, ModelEditRequest, ModelTensorRef, SCHEMA_MODEL_EDIT_REQUEST,
    SCHEMA_MODEL_TENSOR_REF,
};

#[test]
fn edit_and_export_retain_the_other_tensor_and_file_metadata() {
    let root = std::env::temp_dir().join(format!("atlas-file-edit-{}", std::process::id()));
    let store = Store::open(&root).unwrap();
    let header = br#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"ids":{"dtype":"I32","shape":[2],"data_offsets":[8,16]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend([1.0f32, 2.0].into_iter().flat_map(f32::to_le_bytes));
    file.extend([3i32, 7].into_iter().flat_map(i32::to_le_bytes));
    let source = root.join("parent.safetensors");
    std::fs::write(&source, &file).unwrap();
    let parent = import(
        &store,
        &ImportRequest {
            schema: SCHEMA_MODEL_IMPORT_REQUEST.into(),
            path: source.clone(),
        },
    )
    .unwrap();
    let source_model = ModelVersion::load(&store, &parent).unwrap();
    let edited = edit_model(
        &store,
        &parent,
        &ModelTensorRef {
            schema: SCHEMA_MODEL_TENSOR_REF.into(),
            model: parent.clone(),
            tensor: source_model.tensors["w"].clone(),
        },
        &ModelEditRequest {
            schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
            id: "file-edit".into(),
            edits: vec![WeightEdit {
                id: "add".into(),
                target: "w".into(),
                alpha: 2.0,
                terms: vec![RankOneTerm {
                    coefficient: 1.0,
                    u: vec![1.0],
                    v: vec![0.0, 1.0],
                }],
                actor: None,
                reason: None,
            }],
            preservation: Vec::new(),
            drift_tolerance: 0.0,
            numeric_tolerance: 1e-12,
        },
        None,
    )
    .unwrap();
    let artifact = export(&store, &edited.model).unwrap();
    let expected_bytes = std::fs::read(&artifact.path).unwrap();
    assert_eq!(artifact.digest.0, atlas_digest::sha256_hex(&expected_bytes));
    let rebuilt = import(
        &store,
        &ImportRequest {
            schema: SCHEMA_MODEL_IMPORT_REQUEST.into(),
            path: artifact.path,
        },
    )
    .unwrap();
    let rebuilt = ModelVersion::load(&store, &rebuilt).unwrap();
    assert_eq!(rebuilt.configuration, serde_json::json!({"format":"pt"}));
    assert_eq!(rebuilt.tensors["ids"], source_model.tensors["ids"]);
    assert_eq!(
        read_tensor(&store, &rebuilt.tensors["w"]).unwrap(),
        [1.0, 4.0]
    );
    assert_eq!(std::fs::read(source).unwrap(), file);
    std::fs::remove_dir_all(root).unwrap();
}
