//! 寻址清单的定向验证：小型索引 + 真值指针，不依赖模型。

use super::*;
use crate::schema::SCHEMA_WEIGHT_ADDRESS_REQUEST;
use crate::WeightIndex;
use std::collections::BTreeMap;

fn index() -> WeightIndex {
    let mut tensors = BTreeMap::new();
    tensors.insert("model.layers.0.mlp.down_proj.weight".to_string(), vec![16, 32]);
    tensors.insert("model.layers.1.mlp.down_proj.weight".to_string(), vec![16, 32]);
    tensors.insert("model.layers.0.input_layernorm.weight".to_string(), vec![16]);
    tensors.insert("model.embed_tokens.weight".to_string(), vec![24, 16]);
    WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.into(),
        origin: "fixture".into(),
        kind: "safetensors".into(),
        metadata: BTreeMap::new(),
        tensors,
    }
}

fn request() -> AddressBookRequest {
    AddressBookRequest {
        schema: SCHEMA_WEIGHT_ADDRESS_REQUEST.into(),
        index: index(),
        truth_pointers: vec![TruthPointer {
            quantity: "planted_rank_one".into(),
            location: "model.layers.0.mlp.down_proj.weight".into(),
            truth_ref: "truth.json#/rows/0".into(),
        }],
        identifiability: vec![IdentifiabilitySummary {
            location: "model.layers.0.mlp.down_proj.weight".into(),
            status: "identifiable".into(),
            certificate_ref: "identifiability.json".into(),
        }],
    }
}

#[test]
fn matrix_entries_carry_coordinates_and_truth() {
    let book = compile_address_book(&request());
    assert_eq!(book.entries.len(), 4);
    let down = book.entries.iter().find(|e| e.tensor == "model.layers.0.mlp.down_proj.weight").unwrap();
    assert_eq!(down.rows, Some(16));
    assert_eq!(down.cols, Some(32));
    assert_eq!(down.editability, "matrix");
    assert_eq!(down.truth_backing, "planted_truth");
    assert_eq!(down.identifiability_state, "certified");
    assert_eq!(book.addressable_with_truth, 1);
    // embed 也是矩阵但无真值。
    assert_eq!(book.addressable_shape_only, 2); // layer1 down_proj + embed
    assert_eq!(book.not_matrix, 1); // layernorm
}

#[test]
fn missing_evidence_stays_missing_not_zero() {
    let mut req = request();
    req.truth_pointers.clear();
    req.identifiability.clear();
    let book = compile_address_book(&req);
    assert_eq!(book.addressable_with_truth, 0);
    for entry in &book.entries {
        assert_eq!(entry.truth_backing, "undetermined");
        assert_eq!(entry.identifiability_state, "missing");
    }
}

#[test]
fn measurement_suffix_location_matches() {
    let mut req = request();
    req.truth_pointers[0].location = "model.layers.0.mlp.down_proj.weight/input".into();
    let book = compile_address_book(&req);
    assert_eq!(book.addressable_with_truth, 1);
}

#[test]
fn repeated_group_membership_is_recorded() {
    let book = compile_address_book(&request());
    // 两个同形 down_proj 构成重复路径槽；样本级登记。
    let flagged: Vec<_> = book.entries.iter().filter(|e| e.in_repeated_group).collect();
    assert!(!flagged.is_empty());
}

#[test]
fn check_kernel_detects_tampered_counts() {
    let req = request();
    let book = compile_address_book(&req);
    assert!(address_book_violations(&req, &book).is_empty());
    let mut tampered = book.clone();
    tampered.addressable_with_truth = 99;
    assert!(!address_book_violations(&req, &tampered).is_empty());
    let mut entry_tamper = book;
    entry_tamper.entries[0].truth_backing = "planted_truth".into();
    // entries[0] 按名字排序是 embed（无真值），篡改必被检出。
    assert!(!address_book_violations(&req, &entry_tamper).is_empty());
}