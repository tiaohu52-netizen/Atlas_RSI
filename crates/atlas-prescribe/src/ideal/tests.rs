//! `atlas.ideal/1` 的单元测试。
//!
//! 语料刻意只用个位数 token，覆盖三条容易出错的边界：
//! 逐位置 NLL 必须与既有 `ngram::evaluate` 同口径；OOV 必须显式不可达；
//! 类内上限缺失时必须退回绝对上限并写 `absolute_fallback`，不许冒充 class。

use std::collections::BTreeMap;

use crate::ideal::{build, IdealInput, SCHEMA_IDEAL};
use crate::ngram::{build_model, coverage, evaluate};
use crate::probe::{
    ChapterEval, Estimate, EvalSummary, GradientSummary, ModelInfo, ProbeArtifact, ProbeCorpus,
    ProbeTokenizer, SCHEMA_PROBE,
};
use crate::stream::TokenStream;

fn stream(chapters: Vec<Vec<u32>>, vocab_size: usize) -> TokenStream {
    TokenStream {
        vocab_size,
        chapters,
        sha256: "hash".to_string(),
        n_bytes: 0,
    }
}

fn input<'a>(probe: Option<&'a ProbeArtifact>) -> IdealInput<'a> {
    IdealInput {
        model_id: "m",
        weight_hash: "wh",
        declaration_hash: "dh",
        corpus_id: "c",
        corpus_path: "c.json",
        corpus_fingerprint: "fp",
        tokenizer_id: "tok",
        train_chapters: 1,
        holdout_chapters: 1,
        tokens_per_char: Some(0.5),
        order: 2,
        bootstrap_resamples: 16,
        created_at: "2026-10-22T00:00:00+0800".to_string(),
        probe,
    }
}

fn probe() -> ProbeArtifact {
    ProbeArtifact {
        schema: SCHEMA_PROBE.to_string(),
        model: ModelInfo {
            id: "m".to_string(),
            family: "gpt2".to_string(),
            n_params: 8,
            n_layers: 1,
            vocab_size: 8,
            weight_hash: "wh".to_string(),
            declaration_hash: "dh".to_string(),
            targetable_roles: vec!["mlp-like".to_string()],
        },
        corpus: ProbeCorpus {
            id: "c".to_string(),
            path: "c.json".to_string(),
            fingerprint: "fp".to_string(),
            stream: "s.bin".to_string(),
            stream_sha256: "hash".to_string(),
            n_chapters: 2,
            n_chapters_total: 2,
            train_chapters: 1,
            holdout_chapters: 1,
            seq_len: 16,
            train_tokens: 3,
            holdout_tokens: 2,
            train_chars: 6,
            holdout_chars: 4,
            tokens_per_char: 0.5,
        },
        eval: EvalSummary {
            baseline_nll: 3.0,
            baseline_bpc: 3.0 * 0.5 / std::f64::consts::LN_2,
            baseline_hit: 0.5,
            n_tokens: 2,
            aggregation: "macro_by_chapter".to_string(),
            per_chapter: vec![ChapterEval {
                nll: 3.0,
                hit: 0.5,
                n_tokens: 2,
                n_chars: 4,
            }],
            holdout_hits: "01".to_string(),
            holdout_hits_at_k: None,
        },
        gradient: GradientSummary {
            n_batches: 1,
            rank: 8,
            null_seeds: 2,
            total_norm: 1.0,
            snr: 1.0,
            role_energy: BTreeMap::from([("mlp-like".to_string(), 1.0)]),
            layers: Vec::new(),
            modules: Vec::new(),
            linearized_gain: Estimate {
                value: 0.5,
                interval: [0.4, 0.6],
            },
            full_gain: Estimate {
                value: 0.7,
                interval: [0.6, 0.8],
            },
            null_gain: Estimate {
                value: 0.0,
                interval: [0.0, 0.0],
            },
        },
        tokenizer: ProbeTokenizer {
            id: "tok".to_string(),
            eos_id: None,
        },
        created_at: "2026-10-22T00:00:00+0800".to_string(),
        script: "test".to_string(),
    }
}

#[test]
fn absolute_ceiling_matches_evaluate() {
    let train = vec![vec![1, 2, 1, 2]];
    let holdout = vec![vec![1, 2]];
    let stream = stream(vec![train[0].clone(), holdout[0].clone()], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    let expected = evaluate(&build_model(&train, 2), &holdout, 8);
    assert_eq!(artifact.schema, SCHEMA_IDEAL);
    assert!((artifact.absolute.nll_per_token - expected.nll_per_token).abs() < 1e-12);
    assert!((artifact.absolute.macro_nll_per_token - expected.per_chapter_nll[0]).abs() < 1e-12);
    assert_eq!(artifact.absolute.n_tokens, 2);
    assert_eq!(artifact.absolute.order, 2);
}

#[test]
fn oov_positions_are_unreachable_and_listed() {
    let stream = stream(vec![vec![1, 2, 3], vec![1, 4]], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    assert_eq!(artifact.reachability.unreachable_count, 1);
    assert!((artifact.reachability.target_seen_rate - 0.5).abs() < 1e-12);
    assert_eq!(artifact.reachability.unreachable_positions[0].token_id, 4);
    assert_eq!(artifact.reachability.unreachable_positions[0].position, 1);
    let freq = artifact
        .reachability
        .by_frequency
        .iter()
        .find(|s| s.name == "unseen")
        .expect("unseen 分层必须存在");
    assert_eq!(freq.n_positions, 1);
    assert_eq!(freq.target_seen_rate, 0.0);
}

#[test]
fn coverage_matches_existing_definition() {
    let train = vec![vec![1, 2, 1, 2]];
    let holdout = vec![vec![1, 2, 1]];
    let stream = stream(vec![train[0].clone(), holdout[0].clone()], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    for order in 1..=4 {
        let expected = coverage(&train, &holdout, order);
        let got = artifact.reachability.context_coverage[&order.to_string()];
        assert!(
            (got - expected).abs() < 1e-12,
            "order {order}: {got} != {expected}"
        );
    }
}

#[test]
fn class_ceiling_uses_linearized_gain() {
    let p = probe();
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let artifact = build(&input(Some(&p)), &stream).expect("理想模型应可构造");
    assert_eq!(artifact.class.status, "available");
    assert!(artifact.class.class_nll.is_some());
    assert!((artifact.class.class_nll.unwrap() - 2.5).abs() < 1e-12);
    assert_eq!(artifact.deviance.normalizer, "class");
    assert!((artifact.deviance.d_class_nll.unwrap() - 0.5).abs() < 1e-12);
    assert!(artifact.deviance.headroom_class_bpc.is_some());
}

#[test]
fn class_gap_without_probe_has_no_normalizer() {
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    assert_eq!(artifact.class.status, "coverage_gap");
    assert_eq!(artifact.absolute.status, "unchecked");
    assert_eq!(artifact.deviance.normalizer, "missing");
    assert!(artifact.deviance.d_class_nll.is_none());
    assert!(artifact.deviance.normalizer_nll.is_none());
}

#[test]
fn ceiling_worse_than_base_is_not_upper_bound() {
    let mut p = probe();
    p.eval.baseline_nll = 0.1;
    p.eval.baseline_bpc = 0.1 * 0.5 / std::f64::consts::LN_2;
    p.gradient.linearized_gain.value = 0.0;
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let artifact = build(&input(Some(&p)), &stream).expect("理想模型应可构造");
    assert_eq!(artifact.absolute.status, "not_upper_bound");
    assert_eq!(artifact.absolute.is_upper_bound, Some(false));
    assert!(artifact.absolute.bound_gap_nll.unwrap() < 0.0);
    assert!(artifact.deviance.d_model_nll.is_none());
    assert!(super::validate(&artifact).is_ok());
}

#[test]
fn digest_ignores_created_at() {
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let mut a = input(None);
    let mut b = input(None);
    b.created_at = "2099-01-01T00:00:00+0800".to_string();
    let x = build(&a, &stream).expect("理想模型应可构造");
    let y = build(&b, &stream).expect("理想模型应可构造");
    assert_eq!(x.digest, y.digest);
    assert!(!x.frozen.manifest_digest.is_empty());
    a.order = 3;
    let z = build(&a, &stream).expect("理想模型应可构造");
    assert_ne!(x.digest, z.digest);
}

#[test]
fn digest_survives_json_roundtrip() {
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    let text = serde_json::to_string_pretty(&artifact).expect("序列化");
    let back: crate::ideal::IdealArtifact = serde_json::from_str(&text).expect("反序列化");
    assert_eq!(artifact.digest, back.digest, "digest 在 roundtrip 后变化");
    super::validate(&back).expect("roundtrip 后应自洽");
}

#[test]
fn split_out_of_range_is_rejected() {
    let stream = stream(vec![vec![1, 2]], 8);
    let mut bad = input(None);
    bad.train_chapters = 2;
    assert!(build(&bad, &stream).is_err());
}

#[test]
fn probe_identity_mismatch_is_rejected() {
    let p = probe();
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let mut bad = input(Some(&p));
    bad.weight_hash = "other";
    assert!(build(&bad, &stream).is_err());
}

#[test]
fn binding_validation_rejects_foreign_ideal() {
    let stream = stream(vec![vec![1, 2, 1], vec![1, 2]], 8);
    let artifact = build(&input(None), &stream).expect("理想模型应可构造");
    let p = probe();
    let mut profile = sample_profile(&stream);
    profile.model_id = "other".to_string();
    let err = super::validate_binding(&artifact, &p, &profile).unwrap_err();
    assert!(err.contains("profile.model_id"));
}

fn sample_profile(stream: &TokenStream) -> crate::profile::CorpusProfile {
    use crate::profile::{build_profile, ProfileInput};
    build_profile(
        stream,
        &ProfileInput {
            corpus_id: "c",
            model_id: "m",
            tokenizer_id: "tok",
            source_path: "c.json",
            source_fingerprint: "fp",
            n_chapters_total: 2,
            train_chapters: 1,
            holdout_chapters: 1,
            train_chars: 6,
            holdout_chars: 4,
            ngram_order: 2,
            bootstrap_resamples: 1000,
        },
    )
    .expect("测试画像应可构造")
}
