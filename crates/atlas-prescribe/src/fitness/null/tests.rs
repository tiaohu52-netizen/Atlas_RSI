use super::super::types::NullProtocol;
use super::*;

fn args() -> MeasurementArgs {
    MeasurementArgs {
        steps: Some(200),
        lr: Some(1e-4),
        rank: Some(8),
        alpha: Some(16.0),
        seed: Some(0),
        train_chapters: Some(2),
        holdout_chapters: Some(1),
        trainable_params: None,
    }
}

fn band() -> NullBand {
    NullBand {
        mean: 0.0,
        sd: 0.05,
        n: 3,
        source: "haar_random_lora".to_string(),
        protocol: Some(NullProtocol {
            operator: "lora.attn_mlp".to_string(),
            model: Some("m".to_string()),
            corpus: Some("c".to_string()),
            steps: 200,
            lr: 1e-4,
            rank: Some(8),
            content: "haar_random_orthogonal".to_string(),
            seeds: vec![11, 12, 13],
            independent_of_data: true,
            frozen_at: "2026-10-22T00:00:00Z".to_string(),
        }),
    }
}

#[test]
fn matched_band_passes() {
    assert!(check(&band(), "lora.attn_mlp", "m", "c", &args()).is_ok());
}

#[test]
fn missing_protocol_is_rejected() {
    let mut b = band();
    b.protocol = None;
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn operator_mismatch_is_rejected() {
    let mut b = band();
    b.protocol.as_mut().unwrap().operator = "embed.adapter".to_string();
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn missing_model_binding_is_rejected() {
    let mut b = band();
    b.protocol.as_mut().unwrap().model = None;
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn model_or_corpus_mismatch_is_rejected() {
    assert!(check(&band(), "lora.attn_mlp", "other", "c", &args()).is_err());
    assert!(check(&band(), "lora.attn_mlp", "m", "other", &args()).is_err());
}

#[test]
fn budget_mismatch_is_rejected() {
    let mut b = band();
    b.protocol.as_mut().unwrap().steps = 100;
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());

    let mut b = band();
    b.protocol.as_mut().unwrap().rank = Some(4);
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn data_dependent_or_unfrozen_band_is_rejected() {
    let mut b = band();
    b.protocol.as_mut().unwrap().independent_of_data = false;
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());

    let mut b = band();
    b.protocol.as_mut().unwrap().frozen_at.clear();
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn seed_count_must_match_band_n() {
    let mut b = band();
    b.protocol.as_mut().unwrap().seeds = vec![11, 12];
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
    b.n = 2;
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_ok());
}

#[test]
fn duplicate_seeds_are_rejected() {
    let mut b = band();
    b.protocol.as_mut().unwrap().seeds = vec![11, 11, 12];
    assert!(check(&b, "lora.attn_mlp", "m", "c", &args()).is_err());
}

#[test]
fn missing_budget_in_measurement_is_rejected() {
    let mut a = args();
    a.steps = None;
    assert!(check(&band(), "lora.attn_mlp", "m", "c", &a).is_err());
}
