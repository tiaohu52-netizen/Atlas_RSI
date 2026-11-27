use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue { TypedValue { schema: schema.into(), value } }
fn invoke(operation: &str, schema: &str, request: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(operation, &BTreeMap::from([("request".into(), direct(schema, request))]))
}

#[test]
fn explicit_matrix_spectrum_is_callable_and_large_matrix_needs_component() {
    let request = json!({"matrix":[3.0,0.0,0.0,2.0],"rows":2,"cols":2,"relative_tolerance":1e-12,"entropy_floor":1e-15,"top_k":1});
    let result = invoke("weights.spectrum", atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM_REQUEST, request);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM);
    assert_eq!(output.value["singular_values"], json!([3.0, 2.0]));
    // 内核上限是 MAX_EXACT_SVD_DIM（64）：3×3 现在由 Jacobi 直接算，
    // 只有超过上限的矩阵才如实要求组件。
    assert!(atlas_weights::spectrum::MAX_EXACT_SVD_DIM >= 3, "否则这条测试的前提不成立");
    let side = atlas_weights::spectrum::MAX_EXACT_SVD_DIM + 1;
    let large = json!({"matrix":vec![1.0; side * side],"rows":side,"cols":side,"relative_tolerance":1e-12,"entropy_floor":1e-15,"top_k":1});
    let result = invoke("weights.spectrum", atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM_REQUEST, large);
    assert_eq!(result.status, ResultStatus::NeedsComponent, "{result:#?}");
}

#[test]
fn quantization_distinguishes_actual_error_from_bound_and_saturation() {
    let request = |codes: Vec<i64>, original: Option<Vec<f64>>| json!({"schema":atlas_weights::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST,"kind":"weight_quantization_request","codes":codes,"scale":0.5,"zero_point":0,"code_min":-4,"code_max":4,"rounding":"ties_to_even","original":original});
    let no_original = invoke("quantization.error_envelope", atlas_weights::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST, request(vec![1], None));
    assert_eq!(no_original.status, ResultStatus::Ready, "{no_original:#?}");
    let value = no_original.output.unwrap().value;
    assert_eq!(value["actual_error_status"], "actual_unavailable");
    assert_eq!(value["actual_max_absolute_error"], Value::Null);
    assert_eq!(value["error_bound"], 0.25);
    let saturated_request = request(vec![0, 4], Some(vec![0.1, 4.0]));
    let saturated = invoke(
        "quantization.error_envelope",
        atlas_weights::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST,
        saturated_request,
    );
    assert_eq!(saturated.status, ResultStatus::Ready, "{saturated:#?}");
    let value = saturated.output.unwrap().value;
    assert_eq!(value["error_bound_status"], "incomplete_unbounded");
    assert_eq!(value["error_bound"], Value::Null);
    assert_eq!(value["actual_max_absolute_error"], 2.0);
}

#[test]
fn pruning_candidates_preserve_missing_activation_and_gradient() {
    let request=json!({"schema":atlas_weights::schema::SCHEMA_WEIGHT_PRUNING_REQUEST,"kind":"weight_pruning_request","weights":[0.0,2.0,4.0,6.0],"rows":2,"cols":2,"activations":null,"gradients":null,"scope":"row","target_sparsity":0.5});
    let result=invoke("prune.candidates",atlas_weights::schema::SCHEMA_WEIGHT_PRUNING_REQUEST,request);
    assert_eq!(result.status,ResultStatus::Ready,"{result:#?}");
    let value=result.output.unwrap().value;
    assert_eq!(value["storage_metrics"][0]["value"],0.25);
    assert_eq!(value["wanda_status"],"needs_activations");
    assert_eq!(value["movement_status"],"needs_gradients");
    assert_eq!(value["candidates"][0]["scores"][1]["value"],Value::Null);
}

#[test]
fn budget_does_not_turn_missing_dtype_or_route_into_zero() {
    let request=json!({"schema":atlas_weights::schema::SCHEMA_WEIGHT_BUDGET_REQUEST,"kind":"weight_budget_request","tensors":[{"id":"opaque","shape":[2,2],"dtype_bytes":null,"logical_packing":[1,1],"role":"caller-role","route_key":null,"route_gated":true,"block_shape":null}],"pairing_rules":[],"route_histogram":null});
    let result=invoke("param_budget.decompose",atlas_weights::schema::SCHEMA_WEIGHT_BUDGET_REQUEST,request);
    assert_eq!(result.status,ResultStatus::Ready,"{result:#?}");
    let value=result.output.unwrap().value;
    assert_eq!(value["storage_numel"],4);
    assert_eq!(value["storage_bytes"],Value::Null);
    assert_eq!(value["route_gated_upper_bound"],Value::Null);
    assert_eq!(value["route_status"],"needs_route_evidence");
}
