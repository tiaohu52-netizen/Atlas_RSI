//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use serde_json::json;

use crate::archmech::{
    evaluate_attention_saturation, evaluate_gqa_quotient, evaluate_linear_attention_state,
    evaluate_position_resolution, evaluate_rope_spectrum, ArchDeclaration, EntropyParams,
    LinearParams, SaturationParams, YarnScaling,
};
use crate::{AttentionError, SCHEMA_ROPE_SPECTRUM};

fn declaration() -> ArchDeclaration {
    ArchDeclaration {
        schema: crate::SCHEMA_ARCH_DECLARATION.into(),
        rope_theta: Some(10000.0),
        rope_dim: Some(64),
        max_position_embeddings: Some(4096),
        num_attention_heads: Some(32),
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        hidden_size: Some(4096),
        num_hidden_layers: Some(32),
        bytes_per_element: Some(2),
        yarn: None,
        linear: Some(LinearParams {
            num_key_heads: 4,
            num_value_heads: 4,
            key_head_dim: 64,
            value_head_dim: 64,
        }),
        partial_rotary_factor: None,
        qk_rope_head_dim: None,
        saturation: Some(SaturationParams {
            n: 100,
            delta: 0.05,
        }),
        entropy: Some(EntropyParams {
            n: 100,
            range: 0.0,
        }),
        hybrid_rope: None,
        layer_types: None,
    }
}

#[test]
fn rope_spectrum_json_round_trip() {
    let spectrum = evaluate_rope_spectrum(&declaration()).expect("ready");
    let text = serde_json::to_string(&spectrum).expect("serialize");
    let back: crate::archmech::RopeSpectrum = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, spectrum);
    assert_eq!(back.schema, SCHEMA_ROPE_SPECTRUM);
}

#[test]
fn missing_rope_theta_is_missing_not_defaulted() {
    match evaluate_rope_spectrum(&ArchDeclaration {
        rope_theta: None,
        ..declaration()
    }) {
        Err(AttentionError::Missing(reason)) => {
            assert!(reason.contains("rope_theta_absent"), "{reason}");
        }
        other => panic!("缺 rope_theta 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn odd_rope_dim_is_undetermined() {
    match evaluate_rope_spectrum(&ArchDeclaration {
        rope_dim: Some(63),
        ..declaration()
    }) {
        Err(AttentionError::Undetermined(reason)) => {
            assert!(reason.contains("rope_dim_odd"), "{reason}");
        }
        other => panic!("奇 d_r 必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn inconsistent_grouping_keeps_cache_bytes() {
    let quotient = evaluate_gqa_quotient(&ArchDeclaration {
        num_attention_heads: Some(30),
        num_key_value_heads: Some(8),
        ..declaration()
    })
    .expect("ready-ish");
    assert_eq!(quotient.status, "undetermined");
    assert!(quotient.reason.unwrap().contains("group_inconsistent"));
    // 已算出的 cache 字节保留
    assert!(quotient.kv_cache_bytes.is_some());
}

#[test]
fn saturation_ready_carries_bounds() {
    let saturation = evaluate_attention_saturation(&declaration()).expect("ready");
    assert!(saturation.r_sat.unwrap() > 0.0);
    assert!(saturation.entropy_lower_bound.unwrap() > 0.0);
}

#[test]
fn linear_state_and_resolution_ready() {
    let state = evaluate_linear_attention_state(&declaration()).expect("ready");
    assert_eq!(state.rank_bound, Some(64));
    let resolution = evaluate_position_resolution(&declaration()).expect("ready");
    assert!(resolution.exact_alias_set.is_empty());
    assert!(resolution.cycles_period.is_some());
}

#[test]
fn cycles_period_keeps_two_pi_and_tracks_the_yarn_factor() {
    let base = evaluate_position_resolution(&declaration()).expect("ready");
    let period = base.cycles_period.expect("周期必须产出");
    assert!(
        (period - std::f64::consts::TAU).abs() < 1e-12,
        "cycles 周期必须是 2π，不是四舍五入的整数：{period}"
    );

    let mut yarn = declaration();
    yarn.yarn = Some(YarnScaling {
        factor: 4.0,
        original_max_position_embeddings: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
    });
    let scaled = evaluate_position_resolution(&yarn).expect("ready");
    assert!(
        (scaled.cycles_period.expect("周期必须产出") - 4.0 * std::f64::consts::TAU).abs() < 1e-12
    );
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "schema": "atlas.arch_declaration/1",
        "rope_theta": 10000.0,
        "rope_dim": 64,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "bytes_per_element": 2,
        "saturation": {"n": 100, "delta": 0.05}
    });
    let declaration: ArchDeclaration = serde_json::from_value(value).expect("deserialize");
    let spectrum = evaluate_rope_spectrum(&declaration).expect("ready");
    assert_eq!(spectrum.wavelengths.len(), 32);
    let quotient = evaluate_gqa_quotient(&declaration).expect("ready");
    assert_eq!(quotient.group_size, Some(4));
}
