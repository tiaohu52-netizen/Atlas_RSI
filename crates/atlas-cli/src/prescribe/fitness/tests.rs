use serde_json::json;

use super::*;

fn measurement() -> FitnessMeasurement {
    serde_json::from_value(json!({
        "schema": "atlas.fitness_test/1",
        "model": "m",
        "corpus": "c",
        "args": {"steps": 2, "lr": 1e-4, "rank": 8, "seed": 1},
        "base": {"__overall__": {"ce": 2.0, "n": 10}},
        "arms": {
            "lora": {"delta_ce": {"__overall__": 0.3}},
            "embed": {"delta_ce": {"__overall__": 0.2}}
        },
        "null": {"lora": {"mean": 9.0, "sd": 1.0, "n": 2}}
    }))
    .expect("measurement")
}

fn artifact(control: &str) -> NullBandArtifact {
    serde_json::from_value(json!({
        "schema": "atlas.null_band/1",
        "control": control,
        "source": "matched_random_subspace",
        "band": {"mean": 0.2, "sd": 0.1, "n": 3, "source": "multi_seed"},
        "samples": [],
        "created_at": "2026-10-22T00:00:00Z"
    }))
    .expect("artifact")
}

#[test]
fn explicit_band_replaces_embedded_mode_band() {
    let mut measured = measurement();
    apply_null_band(
        &mut measured,
        &artifact("lora.attn_mlp"),
        &OperatorRegistry::builtin(),
    )
    .expect("inject");
    assert!(!measured.null.contains_key("lora"));
    let band = measured.null.get("lora.attn_mlp").expect("band");
    assert!((band.mean - 0.2).abs() < 1e-12);
    assert!((band.sd - 0.1).abs() < 1e-12);
}

#[test]
fn band_without_matching_arm_is_rejected() {
    let mut measured = measurement();
    let error = apply_null_band(
        &mut measured,
        &artifact("ssm.adapter"),
        &OperatorRegistry::builtin(),
    )
    .expect_err("reject");
    assert!(error.contains("没有对应臂"), "{error}");
    assert_eq!(measured.null.len(), 1);
}

#[test]
fn wrong_schema_is_rejected() {
    let mut band = artifact("lora.attn_mlp");
    band.schema = "atlas.fitness/1".to_string();
    let mut measured = measurement();
    let error = apply_null_band(&mut measured, &band, &OperatorRegistry::builtin())
        .expect_err("reject");
    assert!(error.contains(SCHEMA_NULL_BAND), "{error}");
}
