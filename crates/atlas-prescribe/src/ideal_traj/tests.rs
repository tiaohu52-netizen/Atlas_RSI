use std::collections::BTreeMap;

use crate::probe::{
    ChapterEval, Estimate, EvalSummary, GradientSummary, ModelInfo, ProbeArtifact, ProbeCorpus,
    ProbeTokenizer, SCHEMA_PROBE,
};

use super::types::{content_digest, IdealTrajectoryArtifact, SCHEMA_IDEAL_TRAJ};
use super::{build, validate, validate_binding, TrajError, TrajInput};

fn stream() -> crate::stream::TokenStream {
    crate::stream::TokenStream {
        vocab_size: 16,
        chapters: vec![vec![1, 2, 3, 4, 5, 6], vec![1, 2, 3, 7]],
        sha256: "deadbeef".to_string(),
        n_bytes: 0,
    }
}

fn input(probe: Option<&ProbeArtifact>) -> TrajInput<'_> {
    TrajInput {
        model_id: "hf:test/gpt2",
        weight_hash: "w1",
        declaration_hash: "d1",
        corpus_id: "en_general",
        corpus_path: "corpus.json",
        corpus_fingerprint: "sha256:corpus",
        tokenizer_id: "gpt2",
        train_chapters: 1,
        holdout_chapters: 1,
        order: 3,
        threshold: 0.1,
        cap: 8,
        min_separation: 0.2,
        bootstrap_resamples: 64,
        created_at: "2026-10-22T00:00:00Z".to_string(),
        probe,
    }
}

fn probe() -> ProbeArtifact {
    ProbeArtifact {
        schema: SCHEMA_PROBE.to_string(),
        model: ModelInfo {
            id: "hf:test/gpt2".to_string(),
            family: "gpt2".to_string(),
            n_params: 1,
            n_layers: 1,
            vocab_size: 16,
            weight_hash: "w1".to_string(),
            declaration_hash: "d1".to_string(),
            targetable_roles: vec!["attention-like".to_string()],
        },
        corpus: ProbeCorpus {
            id: "en_general".to_string(),
            path: "corpus.json".to_string(),
            fingerprint: "sha256:corpus".to_string(),
            stream: "stream.bin".to_string(),
            stream_sha256: "deadbeef".to_string(),
            n_chapters: 2,
            n_chapters_total: 2,
            train_chapters: 1,
            holdout_chapters: 1,
            seq_len: 4,
            train_tokens: 6,
            holdout_tokens: 4,
            train_chars: 1,
            holdout_chars: 4,
            tokens_per_char: 1.0,
        },
        eval: EvalSummary {
            baseline_nll: 1.0,
            baseline_bpc: 1.0,
            baseline_hit: 2.0 / 3.0,
            n_tokens: 3,
            aggregation: "macro_by_chapter".to_string(),
            per_chapter: vec![ChapterEval {
                nll: 1.0,
                hit: 2.0 / 3.0,
                n_tokens: 3,
                n_chars: 4,
            }],
            holdout_hits: "110".to_string(),
            holdout_hits_at_k: None,
        },
        gradient: GradientSummary {
            n_batches: 1,
            rank: 1,
            null_seeds: 1,
            total_norm: 1.0,
            snr: 1.0,
            role_energy: BTreeMap::from([("attention-like".to_string(), 1.0)]),
            layers: Vec::new(),
            modules: Vec::new(),
            linearized_gain: Estimate {
                value: 0.0,
                interval: [0.0, 0.0],
            },
            full_gain: Estimate {
                value: 0.0,
                interval: [0.0, 0.0],
            },
            null_gain: Estimate {
                value: 0.0,
                interval: [0.0, 0.0],
            },
        },
        tokenizer: ProbeTokenizer {
            id: "gpt2".to_string(),
            eos_id: None,
        },
        created_at: "2026-10-22T00:00:00Z".to_string(),
        script: "test".to_string(),
    }
}

fn build_with_probe() -> IdealTrajectoryArtifact {
    let probe = probe();
    let artifact = build(&input(Some(&probe)), &stream()).expect("构造应成功");
    artifact
}

#[test]
fn acceptable_set_contains_observed_and_respects_cap() {
    let probe = probe();
    let artifact = build_with_probe();
    assert_eq!(artifact.schema, SCHEMA_IDEAL_TRAJ);
    // 3 个目标位置；前两个有上下文支持，第三个是 OOV。
    assert_eq!(artifact.acceptable.n_positions, 3);
    assert!((artifact.acceptable.context_support_rate - 2.0 / 3.0).abs() < 1e-12);
    assert!((artifact.acceptable.oov_target_rate - 1.0 / 3.0).abs() < 1e-12);
    assert!(artifact.acceptable.max_set_size <= artifact.acceptable.cap);
    assert!(artifact.acceptable.include_observed);
    let _ = &probe;
}

#[test]
fn without_probe_model_side_rungs_are_missing() {
    let artifact = build(&input(None), &stream()).expect("构造应成功");
    validate(&artifact).expect("自检应通过");
    for rung in ["R0", "R2", "R5"] {
        let entry = artifact.rung(rung).expect("档位应存在");
        assert_eq!(entry.status, "missing", "{rung}");
        assert!(entry.base_value.is_none());
        assert!(entry
            .missing_measurements
            .iter()
            .any(|m| m == "probe_holdout_hits"));
    }
    let r1 = artifact.rung("R1").expect("R1");
    assert_eq!(r1.status, "measured");
    assert!((r1.base_value.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(artifact.calibration.measured, 1);
    assert_eq!(artifact.calibration.missing, 5);
}

#[test]
fn probe_profiles_r0_r2_r5_and_drops_non_discriminating_rung() {
    let artifact = build_with_probe();
    validate(&artifact).expect("自检应通过");

    let r0 = artifact.rung("R0").expect("R0");
    assert_eq!(r0.status, "proxy");
    assert!((r0.base_value.unwrap() - 2.0 / 3.0).abs() < 1e-12);
    assert!((r0.distance.unwrap() - 1.0 / 3.0).abs() < 1e-12);

    let r2 = artifact.rung("R2").expect("R2");
    assert_eq!(r2.status, "proxy");
    assert!((r2.base_value.unwrap() - 2.0 / 3.0).abs() < 1e-12);

    // 两个频次 1 的位置都被命中：距离为 0，方差为 0，判不出基座与理想。
    let r5 = artifact.rung("R5").expect("R5");
    assert_eq!(r5.status, "dropped");
    assert!(r5.discriminates.is_some_and(|value| !value));
    assert_eq!(r5.separation, None);
    assert_eq!(r5.distance, Some(0.0));

    assert_eq!(artifact.calibration.proxy, 2);
    assert_eq!(artifact.calibration.dropped, 1);
    assert_eq!(artifact.calibration.missing, 2);
}

#[test]
fn digest_ignores_created_at_and_survives_json_roundtrip() {
    let artifact = build_with_probe();
    let before = content_digest(&artifact);
    let mut moved = artifact.clone();
    moved.meta.created_at = "2099-01-01T00:00:00Z".to_string();
    assert_eq!(before, content_digest(&moved));

    let text = serde_json::to_string(&artifact).expect("序列化");
    let back: IdealTrajectoryArtifact = serde_json::from_str(&text).expect("反序列化");
    assert_eq!(before, content_digest(&back));
}

#[test]
fn split_out_of_range_is_rejected() {
    let mut bad = input(None);
    bad.holdout_chapters = 3;
    let err = build(&bad, &stream()).expect_err("应越界");
    assert!(matches!(err, TrajError::SplitOutOfRange { .. }));
}

#[test]
fn binding_rejects_foreign_model() {
    let artifact = build_with_probe();
    let probe = probe();
    validate_binding(&artifact, &probe).expect("同源应通过");

    let mut foreign = artifact.clone();
    foreign.base.model_id = "hf:other".to_string();
    let err = validate_binding(&foreign, &probe).expect_err("异源应失败");
    assert!(err.contains("model_id"));
}

#[test]
fn validate_rejects_missing_rung_with_readings() {
    let mut artifact = build_with_probe();
    let r0 = artifact
        .rungs
        .iter_mut()
        .find(|rung| rung.rung == "R0")
        .expect("R0");
    r0.status = "missing".to_string();
    let err = validate(&artifact).expect_err("不应通过");
    assert!(err.contains("标 missing 却带读数"), "{err}");
}

#[test]
fn validate_rejects_forged_digest() {
    let mut artifact = build_with_probe();
    artifact.digest = "sha256:00".to_string();
    let err = validate(&artifact).expect_err("不应通过");
    assert!(err.contains("digest"));
}

#[test]
fn topk_probe_switches_r0_to_set_hit_and_binding_enforces_it() {
    let mut probe = probe();
    probe.eval.holdout_hits_at_k = Some(vec!["110".to_string(), "111".to_string()]);
    probe.validate().expect("累积 top-k 位串应自洽");

    let artifact = build(&input(Some(&probe)), &stream()).expect("构造应成功");
    validate(&artifact).expect("自检应通过");
    validate_binding(&artifact, &probe).expect("同源应通过");

    let r0 = artifact.rung("R0").expect("R0");
    assert_eq!(r0.statistic, "token_set_hit_at_k");
    assert_eq!(r0.source, "probe_holdout_hits_at_k");
    // 取最宽一档：top-2 覆盖全部 3 个目标位置。
    assert!((r0.base_value.unwrap() - 1.0).abs() < 1e-12);
    assert!(r0
        .missing_measurements
        .iter()
        .any(|m| m == "target_set_c_hit"));

    let mut forged = artifact.clone();
    let forged_r0 = forged
        .rungs
        .iter_mut()
        .find(|rung| rung.rung == "R0")
        .expect("R0");
    forged_r0.statistic = "token_top1_hit".to_string();
    forged_r0.source = "probe_holdout_hits".to_string();
    let err = validate_binding(&forged, &probe).expect_err("口径不一致应失败");
    assert!(err.contains("R0 口径"), "{err}");
}

#[test]
fn probe_rejects_non_monotone_or_mismatched_topk_bits() {
    let mut bad = probe();
    bad.eval.holdout_hits_at_k = Some(vec!["110".to_string(), "100".to_string()]);
    let err = bad.validate().expect_err("命中退化应失败");
    assert!(err.contains("单调不减"), "{err}");

    let mut bad = probe();
    bad.eval.holdout_hits_at_k = Some(vec!["111".to_string(), "111".to_string()]);
    let err = bad.validate().expect_err("首档必须等于 holdout_hits");
    assert!(err.contains("holdout_hits_at_k[0]"), "{err}");

    let mut bad = probe();
    bad.eval.holdout_hits_at_k = Some(vec!["110".to_string()]);
    let err = bad.validate().expect_err("至少两档");
    assert!(err.contains("至少要"), "{err}");
}
