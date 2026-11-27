use super::*;
use serde_json::json;

fn index(tensors: serde_json::Value) -> WeightIndex {
    serde_json::from_value(json!({
        "schema": crate::schema::SCHEMA_WEIGHT_INDEX,
        "origin": "anonymous-fixture",
        "kind": "safetensors",
        "metadata": {},
        "tensors": tensors,
    }))
    .unwrap()
}

#[test]
fn discovers_repeated_numeric_slots_without_family_registration() {
    let mut tensors = serde_json::Map::new();
    for layer in 0..4 {
        tensors.insert(format!("opaque.{layer}.projection.a"), json!([64, 128]));
        tensors.insert(format!("opaque.{layer}.projection.b"), json!([128, 64]));
    }
    let result = discover_weight_structure(&index(serde_json::Value::Object(tensors)));
    assert_eq!(result.tensor_count, 8);
    assert!(result.repeated_groups.iter().any(|group| {
        group.path_slot == "opaque.#.projection.a"
            && group.instances == 4
            && group.shape_consistent
    }));
}

#[test]
fn discovers_anonymous_repeated_expert_bundles_from_numeric_coordinates() {
    let mut tensors = serde_json::Map::new();
    for layer in 0..4 {
        for expert in 0..6 {
            let prefix = format!("opaque.{layer}.{expert}");
            tensors.insert(format!("{prefix}.a"), json!([32, 64]));
            tensors.insert(format!("{prefix}.b"), json!([64, 32]));
            tensors.insert(format!("{prefix}.c"), json!([32, 64]));
        }
    }
    let result = discover_weight_structure(&index(serde_json::Value::Object(tensors)));
    assert!(result.numeric_slot_bundles.iter().any(|bundle| {
        bundle.coordinate_rank == 2
            && bundle.instances == 24
            && bundle.shape_consistent
            && bundle.shape_signature.len() == 3
    }));
}

#[test]
fn shape_conflicts_and_matrix_ambiguity_remain_candidates() {
    let index = index(json!({
        "slot.0.left": [8, 16],
        "slot.1.left": [8, 16],
        "slot.2.left": [9, 16],
        "slot.0.right": [16, 8],
        "slot.1.right": [16, 8],
        "slot.2.right": [16, 9]
    }));
    let result = discover_weight_structure(&index);
    assert!(result.repeated_groups.iter().any(|group| {
        group.path_slot == "slot.#.left" && !group.shape_consistent
    }));
    assert!(result.matrix_compatibilities.iter().all(|compatibility| {
        compatibility.basis.contains("no graph edge asserted")
    }));
}

#[test]
fn scale_pair_requires_shape_compatibility() {
    let index = index(json!({
        "opaque.block.weight": [64, 128],
        "opaque.block.scale": [2, 8],
        "opaque.bad.weight": [63, 128],
        "opaque.bad.scale": [2, 8]
    }));
    let result = discover_weight_structure(&index);
    assert_eq!(result.scale_pairs.len(), 2);
    assert_eq!(result.invalid_scale_pair_count, 1);
    assert!(result.scale_pairs.iter().any(|pair| pair.status == "shape_compatible"));
    assert!(result.scale_pairs.iter().any(|pair| pair.status == "shape_conflict"));
}

#[test]
fn anonymous_40_by_384_index_produces_repeated_mathematical_candidates() {
    let mut tensors = serde_json::Map::new();
    tensors.insert("x.0.summary".into(), json!([40, 384]));
    for layer in 0..40 {
        for expert in 0..384 {
            let prefix = format!("x.{layer}.{expert}");
            tensors.insert(format!("{prefix}.p"), json!([2304, 2560]));
            tensors.insert(format!("{prefix}.q"), json!([5120, 1152]));
            tensors.insert(format!("{prefix}.r"), json!([2304, 2560]));
            tensors.insert(format!("{prefix}.s"), json!([2304, 160]));
            tensors.insert(format!("{prefix}.t"), json!([5120, 72]));
            tensors.insert(format!("{prefix}.u"), json!([2304, 160]));
        }
    }
    let result = discover_weight_structure(&index(serde_json::Value::Object(tensors)));
    assert_eq!(result.tensor_count, 40 * 384 * 6 + 1);
    assert!(result.numeric_slot_bundles.iter().any(|bundle| {
        bundle.path_slot == "x"
            && bundle.coordinate_rank == 2
            && bundle.instances == 40 * 384
            && bundle.shape_consistent
            && bundle.shape_signature.len() == 6
    }));
    assert!(result.numeric_coordinate_axes.iter().any(|axis| {
        axis.path_slot == "x" && axis.position == 0 && axis.distinct_values == 40
    }));
    assert!(result.numeric_coordinate_axes.iter().any(|axis| {
        axis.path_slot == "x" && axis.position == 1 && axis.distinct_values == 384
    }));
    assert!(result.numeric_coordinate_axes.iter().all(|axis| axis.contiguous));
    assert!(result.axis_cardinality_matches.iter().any(|matched| {
        matched.path_slot == "x"
            && matched.coordinate_position == 0
            && matched.coordinate_cardinality == 40
    }));
    assert!(result.axis_cardinality_matches.iter().any(|matched| {
        matched.path_slot == "x"
            && matched.coordinate_position == 1
            && matched.coordinate_cardinality == 384
    }));
}

#[test]
fn renaming_numeric_slots_does_not_change_shape_discovery() {
    let a = index(json!({
        "x.0.a": [4, 8], "x.1.a": [4, 8], "x.0.b": [8, 4], "x.1.b": [8, 4]
    }));
    let b = index(json!({
        "renamed.7.left": [4, 8], "renamed.9.left": [4, 8],
        "renamed.7.right": [8, 4], "renamed.9.right": [8, 4]
    }));
    let da = discover_weight_structure(&a);
    let db = discover_weight_structure(&b);
    assert_eq!(da.shape_cohorts.iter().map(|x| (&x.shape, x.count)).collect::<Vec<_>>(),
               db.shape_cohorts.iter().map(|x| (&x.shape, x.count)).collect::<Vec<_>>());
    assert_eq!(da.repeated_groups.len(), db.repeated_groups.len());
    assert!(da.repeated_groups.iter().all(|group| group.shape_consistent));
}
