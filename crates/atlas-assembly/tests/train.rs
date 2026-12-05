use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::json;
use std::collections::BTreeMap;

fn input(schema: &str, value: serde_json::Value) -> BTreeMap<String, TypedValue> {
    BTreeMap::from([(
        "request".into(),
        TypedValue { schema: schema.into(), value },
    )])
}

#[test]
fn train_operations_are_registered_and_invokable_through_the_native_catalog() {
    let catalog = Catalog::discover();
    for operation in [
        "train.paired_sample_size",
        "train.chapter_effects",
        "train.paired_inference",
        "train.measurements",
        "train.direction_map",
    ] {
        assert!(catalog.operation(operation).is_some(), "missing {operation}");
    }

    let result = catalog.invoke(
        "train.paired_sample_size",
        &input(
            atlas_train::SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST,
            json!({
                "sd_chapter": {"value": 0.07071067811865477},
                "mde": 0.05,
                "alpha": 0.05,
                "power": 0.8,
                "estimator": "normal_approximation_paired",
                "alternative": "two_sided"
            }),
        ),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_train::SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE);
    assert_eq!(output.value["status"], "ready");
    assert_eq!(output.value["n_pairs"], 32);
    assert_eq!(output.value["sd_pair_derivation"], "sd_chapter_times_sqrt_2");
}

#[test]
fn train_missing_measurements_are_typed_results_not_default_values() {
    let catalog = Catalog::discover();
    let result = catalog.invoke(
        "train.paired_sample_size",
        &input(
            atlas_train::SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST,
            json!({
                "mde": 0.05,
                "alpha": 0.05,
                "power": 0.8,
                "estimator": "normal_approximation_paired",
                "alternative": "two_sided"
            }),
        ),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing");
    assert!(output.value.get("n_pairs").is_none());
    assert!(output.value["reason"].as_str().unwrap().contains("no variance default"));
}

#[test]
fn train_direction_map_consumes_raw_matrices_without_numpy_math() {
    let catalog = Catalog::discover();
    let result = catalog.invoke(
        "train.direction_map",
        &input(
            atlas_train::SCHEMA_TRAIN_DIRECTION_MAP_REQUEST,
            json!({
                "groups": [
                    {"id":"a","human":{"value":[[1.0,0.0],[1.0,0.0]]},"wrong":{"value":[[2.0,1.0],[2.0,1.0]]}},
                    {"id":"b","human":{"value":[[0.0,0.0],[0.0,0.0]]},"wrong":{"value":[[1.0,-1.0],[1.0,-1.0]]}}
                ],
                "estimator": "mean_wrong_minus_human",
                "unit": "state_delta"
            }),
        ),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_train::SCHEMA_TRAIN_DIRECTION_MAP);
    assert_eq!(output.value["mean_human_wrong_direction"], json!([1.0, 0.0]));
    assert_eq!(output.value["pairwise_cosine_mean"], 0.0);
    assert_eq!(output.value["pairwise_cosine_min"], 0.0);
}

#[test]
fn remaining_train_operations_route_their_typed_requests() {
    let catalog = Catalog::discover();
    let cases = [
        (
            "train.chapter_effects",
            atlas_train::SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST,
            atlas_train::SCHEMA_TRAIN_CHAPTER_EFFECTS,
            json!({
                "chapters": [
                    {"id":"a","baseline":{"value":2.0},"arm":{"value":1.5}},
                    {"id":"b","baseline":{"value":3.0},"arm":{"value":2.0}}
                ],
                "estimator":"paired_cohens_dz",
                "unit":"nll"
            }),
        ),
        (
            "train.paired_inference",
            atlas_train::SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST,
            atlas_train::SCHEMA_TRAIN_PAIRED_INFERENCE,
            json!({
                "observations": [
                    {"id":"a","baseline":{"value":2.0},"arm":{"value":1.5}},
                    {"id":"b","baseline":{"value":3.0},"arm":{"value":2.0}}
                ],
                "confidence_level":0.9,
                "bootstrap_resamples":8,
                "permutations":8,
                "seed":1,
                "estimator":"mean_difference"
            }),
        ),
        (
            "train.measurements",
            atlas_train::SCHEMA_TRAIN_MEASUREMENTS_REQUEST,
            atlas_train::SCHEMA_TRAIN_MEASUREMENTS,
            json!({
                "baseline_nll":{"value":2.0},
                "arm_nll":{"value":1.0},
                "positions":{"value":10},
                "seconds":{"value":2.0},
                "windows":{"value":1},
                "baseline_gradient":{"value":[1.0,0.0]},
                "arm_gradient":{"value":[0.0,1.0]}
            }),
        ),
    ];
    for (operation, request_schema, result_schema, request) in cases {
        let result = catalog.invoke(operation, &input(request_schema, request));
        assert_eq!(result.status, ResultStatus::Ready, "{operation}: {result:#?}");
        let output = result.output.unwrap();
        assert_eq!(output.schema, result_schema, "{operation}");
        assert_eq!(output.value["status"], "ready", "{operation}");
    }
}
