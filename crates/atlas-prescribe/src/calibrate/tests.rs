use super::*;

fn obs(corpus: &str, x: f64, y: f64) -> Observation {
    let mut features = FeatureVector {
        baseline_bpc: x,
        log_params: 18.0,
        grad_snr: 0.5,
        rank_energy: 0.8,
        coverage4: 0.2,
        entropy_bpc: 1.0,
        repeat4: 0.1,
        linearized_gain_bpc: y,
        ngram_ceiling_bpc: 2.0,
        baseline_hit: 0.3,
    };
    // 让其余特征带一点变化，避免标准化除零后所有列相同
    features.grad_snr += x * 0.01;
    Observation {
        model: "m".to_string(),
        corpus: corpus.to_string(),
        features,
        target_bpc: y,
    }
}

#[test]
fn fit_recovers_monotone_signal() {
    let mut observations = Vec::new();
    for c in 0..5 {
        for i in 0..5 {
            let x = 0.5 + 0.1 * i as f64 + 0.01 * c as f64;
            let y = 0.4 * x + 0.02 * c as f64;
            observations.push(obs(&format!("c{c}"), x, y));
        }
    }
    let cal = fit(&observations, 0.02, "t", 0.1).expect("fit");
    assert_eq!(cal.weights.len(), cal.active_features.len());
    assert!(cal.active_features.iter().any(|f| f == "baseline_bpc"));
    assert!(
        cal.loco.median_spearman > 0.9,
        "median={}",
        cal.loco.median_spearman
    );
    let f = observations[0].features.clone();
    let p = predict(&cal, &f).expect("predict");
    assert!(p.is_finite());
}

#[test]
fn rejects_short_input() {
    let observations = vec![obs("c", 1.0, 1.0); 3];
    assert!(matches!(
        fit(&observations, 0.0, "t", 0.1),
        Err(CalibrateError::NotEnough(_))
    ));
}

mod from_measurements_honesty {
    use super::*;
    use crate::probe::{
        ChapterEval, Estimate, EvalSummary, GradientSummary, ModelInfo, ProbeCorpus, ProbeTokenizer,
        SCHEMA_PROBE,
    };
    use crate::profile::{build_profile, ProfileInput};
    use crate::stream::TokenStream;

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
                train_tokens: 6,
                holdout_tokens: 4,
                train_chars: 6,
                holdout_chars: 4,
                tokens_per_char: 0.5,
            },
            eval: EvalSummary {
                baseline_nll: 3.0,
                baseline_bpc: 3.0 * 0.5 / std::f64::consts::LN_2,
                baseline_hit: 0.5,
                n_tokens: 4,
                aggregation: "macro_by_chapter".to_string(),
                per_chapter: vec![ChapterEval {
                    nll: 3.0,
                    hit: 0.5,
                    n_tokens: 4,
                    n_chars: 4,
                }],
                holdout_hits: "0101".to_string(),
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

    // 训练段与留出段共享 4-gram ⇒ coverage["4"] 实测为 1.0（明确非 0）。
    fn profile() -> CorpusProfile {
        let stream = TokenStream {
            vocab_size: 8,
            chapters: vec![vec![1, 2, 1, 2, 1, 2], vec![1, 2, 1, 2]],
            sha256: "hash".to_string(),
            n_bytes: 0,
        };
        build_profile(
            &stream,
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
                ngram_order: 4,
                bootstrap_resamples: 64,
            },
        )
        .expect("测试画像应可构造")
    }

    #[test]
    fn missing_coverage4_is_error_not_zero() {
        let p = probe();
        let mut prof = profile();
        assert!(prof.ngram.coverage.remove("4").is_some(), "前提：实测 coverage[4] 存在");
        let err = FeatureVector::from_measurements(&p, &prof)
            .expect_err("缺 coverage[4] 必须报错，不得补零");
        assert!(
            matches!(
                &err,
                ProfileError::MissingNgramStatistic { statistic, order }
                    if statistic == "coverage" && order == "4"
            ),
            "应指名缺 coverage 阶数 4，实得 {err:?}"
        );
    }

    #[test]
    fn missing_repeat4_is_error_not_zero() {
        let p = probe();
        let mut prof = profile();
        assert!(prof.ngram.self_repeat.remove("4").is_some(), "前提：实测 self_repeat[4] 存在");
        let err = FeatureVector::from_measurements(&p, &prof)
            .expect_err("缺 self_repeat[4] 必须报错，不得补零");
        assert!(
            matches!(
                &err,
                ProfileError::MissingNgramStatistic { statistic, order }
                    if statistic == "self_repeat" && order == "4"
            ),
            "应指名缺 self_repeat 阶数 4，实得 {err:?}"
        );
    }

    #[test]
    fn complete_profile_uses_measured_coverage_not_fabricated_zero() {
        let p = probe();
        let prof = profile();
        let measured = prof.ngram.coverage["4"];
        assert!(measured > 0.0, "夹具前提：coverage[4] 实测应非 0，实得 {measured}");
        let fv = FeatureVector::from_measurements(&p, &prof).expect("完整画像应可构造");
        assert_eq!(fv.coverage4, measured, "coverage4 必须取实测值，不得是补零的 0");
        assert_eq!(fv.repeat4, prof.ngram.self_repeat["4"]);
    }
}
