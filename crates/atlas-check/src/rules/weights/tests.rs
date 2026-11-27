//! 权重规则定向验证：真产物通过，篡改被拒。

use super::*;
use atlas_weights::{
    compile_address_book, evaluate_edit_program, matrix_digest, AddressBookRequest,
    PreservationConstraint, RankOneTerm, WeightEdit, WeightEditRequest, WeightIndex,
};
use std::collections::BTreeMap;

fn edit_request() -> WeightEditRequest {
    let matrix = vec![1.0, 0.0, 0.0, 1.0];
    WeightEditRequest {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_EDIT_REQUEST.into(),
        id: "rule-test".into(),
        target: "t.weight".into(),
        parent_digest: matrix_digest(&matrix),
        parent_matrix: matrix,
        rows: 2,
        cols: 2,
        edits: vec![WeightEdit {
            id: "e".into(),
            target: "t.weight".into(),
            alpha: 1.0,
            terms: vec![RankOneTerm { coefficient: 1.0, u: vec![1.0, 0.0], v: vec![1.0, 0.0] }],
            actor: None,
            reason: None,
        }],
        preservation: vec![PreservationConstraint {
            id: "p".into(),
            target: "t.weight".into(),
            rows: vec![0.0, 1.0],
            row_count: 1,
            row_width: 2,
            provenance: None,
        }],
        drift_tolerance: 1e-9,
        numeric_tolerance: 1e-12,
    }
}

#[test]
fn genuine_edit_result_passes() {
    let result = evaluate_edit_program(&edit_request()).unwrap();
    let value = serde_json::to_value(&result).unwrap();
    assert!(check_weights_edit_sound(&value).is_empty());
}

#[test]
fn tampered_edit_result_is_rejected() {
    let mut result = evaluate_edit_program(&edit_request()).unwrap();
    result.result_matrix[0] += 0.25;
    let value = serde_json::to_value(&result).unwrap();
    assert!(!check_weights_edit_sound(&value).is_empty());
}

#[test]
fn executed_authority_is_rejected() {
    let mut result = evaluate_edit_program(&edit_request()).unwrap();
    result.authority = "executed".into();
    let value = serde_json::to_value(&result).unwrap();
    let violations = check_weights_edit_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("proposal")));
}

fn address_request() -> AddressBookRequest {
    let mut tensors = BTreeMap::new();
    tensors.insert("a.weight".to_string(), vec![4, 4]);
    tensors.insert("a.norm".to_string(), vec![4]);
    AddressBookRequest {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_ADDRESS_REQUEST.into(),
        index: WeightIndex {
            schema: atlas_weights::schema::SCHEMA_WEIGHT_INDEX.into(),
            origin: "fixture".into(),
            kind: "safetensors".into(),
            metadata: BTreeMap::new(),
            tensors,
        },
        truth_pointers: vec![],
        identifiability: vec![],
    }
}

#[test]
fn genuine_address_book_passes() {
    let book = compile_address_book(&address_request());
    let value = serde_json::to_value(&book).unwrap();
    assert!(check_weights_address_sound(&value).is_empty());
}

#[test]
fn tampered_address_counts_are_rejected() {
    let mut book = compile_address_book(&address_request());
    book.addressable_shape_only = 42;
    let value = serde_json::to_value(&book).unwrap();
    assert!(!check_weights_address_sound(&value).is_empty());
}