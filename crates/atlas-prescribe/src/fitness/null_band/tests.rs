use serde_json::json;

use super::*;

fn measurement(seed: u64, steps: u64, delta: f64) -> FitnessMeasurement {
    serde_json::from_value(json!({
        "schema": "atlas.fitness_test/1",
        "model": "m",
        "corpus": "c",
        "args": {"steps": steps, "lr": 0.0002, "rank": 8, "seed": seed},
        "base": {"__overall__": {"ce": 2.0, "n": 10}},
        "arms": {
            "lora_orth": {
                "after": {"__overall__": {"ce": 2.0 - delta, "n": 10}},
                "delta_ce": {"__overall__": delta}
            }
        }
    }))
    .expect("measurement")
}

fn meta(operator: &str, content: &str) -> NullArmMeta {
    NullArmMeta {
        operator: operator.to_string(),
        content: content.to_string(),
        source: "matched_random".to_string(),
        band_source: "multi_seed_random".to_string(),
    }
}

fn lora_meta() -> NullArmMeta {
    meta("lora.attn_mlp", "haar_random_orthogonal_lora_subspace")
}

fn runs() -> Vec<(String, FitnessMeasurement)> {
    vec![
        ("r11".to_string(), measurement(11, 2, 0.1)),
        ("r12".to_string(), measurement(12, 2, 0.2)),
        ("r13".to_string(), measurement(13, 2, 0.3)),
    ]
}

#[test]
fn aggregates_mean_and_sample_sd() {
    let artifact =
        aggregate(&runs(), "lora_orth", &lora_meta(), "2026-10-22T00:00:00Z").unwrap();
    assert_eq!(artifact.schema, SCHEMA_NULL_BAND);
    assert_eq!(artifact.control, "lora.attn_mlp");
    assert!((artifact.band.mean - 0.2).abs() < 1e-12);
    assert!((artifact.band.sd - 0.1).abs() < 1e-12);
    assert_eq!(artifact.band.n, 3);
    assert_eq!(artifact.samples.len(), 3);
    let protocol = artifact.band.protocol.expect("protocol");
    assert_eq!(protocol.operator, "lora.attn_mlp");
    assert_eq!(protocol.model.as_deref(), Some("m"));
    assert_eq!(protocol.corpus.as_deref(), Some("c"));
    assert_eq!(protocol.steps, 2);
    assert_eq!(protocol.rank, Some(8));
    assert_eq!(protocol.seeds, vec![11, 12, 13]);
    assert!(protocol.independent_of_data);
    assert_eq!(protocol.frozen_at, "2026-10-22T00:00:00Z");
}

#[test]
fn fewer_than_two_runs_is_rejected() {
    let mut only = runs();
    only.truncate(1);
    assert!(aggregate(&only, "lora_orth", &lora_meta(), "now").is_err());
}

#[test]
fn budget_mismatch_is_rejected() {
    let mut items = runs();
    items[2].1 = measurement(13, 3, 0.3);
    assert!(aggregate(&items, "lora_orth", &lora_meta(), "now").is_err());
}

#[test]
fn duplicate_seed_is_rejected() {
    let mut items = runs();
    items[2].1 = measurement(11, 2, 0.3);
    assert!(aggregate(&items, "lora_orth", &lora_meta(), "now").is_err());
}

#[test]
fn zero_variance_is_rejected() {
    let items = vec![
        ("a".to_string(), measurement(11, 2, 0.2)),
        ("b".to_string(), measurement(12, 2, 0.2)),
    ];
    assert!(aggregate(&items, "lora_orth", &lora_meta(), "now").is_err());
}

#[test]
fn vector_random_arm_maps_to_vector_inject() {
    let items: Vec<(String, FitnessMeasurement)> = vec![
        (
            "v11".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.02, "rank": null, "seed": 11},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"vector_rand": {"delta_ce": {"__overall__": 0.1}}}
            }))
            .unwrap(),
        ),
        (
            "v12".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.02, "rank": null, "seed": 12},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"vector_rand": {"delta_ce": {"__overall__": 0.2}}}
            }))
            .unwrap(),
        ),
    ];
    let artifact = aggregate(
        &items,
        "vector_rand",
        &meta(
            "vector.inject",
            "random_same_init_direction_uniform_random_token_labels",
        ),
        "now",
    )
    .unwrap();
    assert_eq!(artifact.control, "vector.inject");
    let protocol = artifact.band.protocol.expect("protocol");
    assert_eq!(protocol.operator, "vector.inject");
    assert_eq!(protocol.rank, None);
    assert_eq!(protocol.seeds, vec![11, 12]);
}

#[test]
fn ternary_random_arm_maps_to_ternary_edit() {
    let items: Vec<(String, FitnessMeasurement)> = vec![
        (
            "t11".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.01, "rank": null, "seed": 11},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"ternary_rand": {"delta_ce": {"__overall__": 0.1}}}
            }))
            .unwrap(),
        ),
        (
            "t12".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.01, "rank": null, "seed": 12},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"ternary_rand": {"delta_ce": {"__overall__": 0.2}}}
            }))
            .unwrap(),
        ),
    ];
    let artifact = aggregate(
        &items,
        "ternary_rand",
        &meta(
            "ternary.edit",
            "random_same_topk_uniform_random_token_labels",
        ),
        "now",
    )
    .unwrap();
    assert_eq!(artifact.control, "ternary.edit");
    assert_eq!(artifact.source, "matched_random");
    let protocol = artifact.band.protocol.expect("protocol");
    assert_eq!(protocol.operator, "ternary.edit");
    assert_eq!(
        protocol.content,
        "random_same_topk_uniform_random_token_labels"
    );
    assert_eq!(protocol.rank, None);
    assert_eq!(protocol.seeds, vec![11, 12]);
}

#[test]
fn unregistered_arm_is_rejected() {
    assert!(aggregate(&runs(), "lora_null", &lora_meta(), "now").is_err());
}

#[test]
fn content_random_arm_maps_to_its_operator() {
    let items: Vec<(String, FitnessMeasurement)> = vec![
        (
            "e11".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.0002, "rank": 8, "seed": 11},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"embed_rand": {"delta_ce": {"__overall__": 0.1}}}
            }))
            .unwrap(),
        ),
        (
            "e12".to_string(),
            serde_json::from_value(json!({
                "schema": "atlas.fitness_test/1",
                "model": "m",
                "corpus": "c",
                "args": {"steps": 2, "lr": 0.0002, "rank": 8, "seed": 12},
                "base": {"__overall__": {"ce": 2.0, "n": 10}},
                "arms": {"embed_rand": {"delta_ce": {"__overall__": 0.2}}}
            }))
            .unwrap(),
        ),
    ];
    let artifact = aggregate(
        &items,
        "embed_rand",
        &meta("embed.adapter", "uniform_random_token_labels"),
        "now",
    )
    .unwrap();
    assert_eq!(artifact.control, "embed.adapter");
    assert_eq!(artifact.source, "matched_random");
    let protocol = artifact.band.protocol.expect("protocol");
    assert_eq!(protocol.content, "uniform_random_token_labels");
    assert_eq!(protocol.operator, "embed.adapter");
    assert!(protocol.independent_of_data);
}
