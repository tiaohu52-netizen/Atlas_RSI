//! 画像组装的端到端测试。
//!
//! 放在集成测试里而非 `profile.rs` 内部，是为了让实现文件保持在可读长度；
//! 这里只通过 crate 的公开 API 构造流并校验 JSON 画像的形状。

use atlas_prescribe::{
    build_profile, CorpusProfile, ProfileError, ProfileInput, TokenStream, SCHEMA_CORPUS_PROFILE,
};

fn sample_stream() -> TokenStream {
    TokenStream {
        vocab_size: 16,
        chapters: vec![
            vec![1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            vec![2, 3, 4, 5, 2, 3, 4, 5],
            vec![1, 2, 3, 9, 9],
        ],
        sha256: "0123456789abcdef".to_string(),
        n_bytes: 1024,
    }
}

fn input() -> ProfileInput<'static> {
    ProfileInput {
        corpus_id: "corpus-a",
        model_id: "model-a",
        tokenizer_id: "tok-a",
        source_path: "/data/a.jsonl",
        source_fingerprint: "feedface",
        n_chapters_total: 3,
        train_chapters: 2,
        holdout_chapters: 1,
        train_chars: 100,
        holdout_chars: 10,
        ngram_order: 4,
        bootstrap_resamples: 1000,
    }
}

#[test]
fn profile_counts_and_metrics() {
    let stream = sample_stream();
    let profile = build_profile(&stream, &input()).expect("profile");

    assert_eq!(profile.schema, SCHEMA_CORPUS_PROFILE);
    assert_eq!(profile.split.train_chapters, 2);
    assert_eq!(profile.split.holdout_chapters, 1);
    assert_eq!(profile.split.train_tokens, 20);
    assert_eq!(profile.split.holdout_tokens, 5);
    assert!((profile.split.tokens_per_char - 0.5).abs() < 1e-12);
    // 留出 token 1,2,3,9,9 中只有 1/2/3 在训练段出现。
    assert!((profile.ngram.coverage["1"] - 0.6).abs() < 1e-12);
    assert!(profile.ngram.ceiling.bpc.is_finite());
    assert!(profile.ngram.ceiling.bpc > 0.0);
    assert_eq!(profile.fingerprint, stream.sha256);
    assert_eq!(profile.ngram.orders, vec![1, 2, 3, 4]);
    assert_eq!(profile.tokens.top_tokens[0].id, 2);
    assert_eq!(profile.tokens.top_tokens[0].count, 4);
    assert!(profile.tokens.unigram_entropy_bits > 0.0);
    assert!(profile.tokens.bigram_conditional_entropy_bits >= 0.0);
    assert_eq!(profile.structure.mean_tokens, Some(10.0));
}

#[test]
fn empty_training_corpus_reports_unmeasured_structure() {
    // 空训练语料（train_chapters=0）：章节结构统计**未测**，
    // 不得发布成「0 token 的文档」。
    let stream = sample_stream();
    let mut empty = input();
    empty.train_chapters = 0;
    empty.holdout_chapters = 3;
    empty.n_chapters_total = 3;
    let profile = build_profile(&stream, &empty).expect("profile");
    assert_eq!(profile.structure.mean_tokens, None);
    assert_eq!(profile.structure.p50_tokens, None);
    assert_eq!(profile.structure.p90_tokens, None);
    assert_eq!(profile.structure.short_ratio, None);
    // 未测的字段不进 JSON（缺省，不是 0.0）。
    let json = serde_json::to_value(&profile).expect("serialize profile");
    let structure = &json["structure"];
    for key in ["mean_tokens", "p50_tokens", "p90_tokens", "short_ratio"] {
        assert!(
            structure.get(key).is_none(),
            "{key} 必须是未测缺省：{structure}"
        );
    }
}

#[test]
fn split_out_of_range() {
    let stream = sample_stream();
    let mut bad = input();
    bad.train_chapters = 3;
    match build_profile(&stream, &bad) {
        Err(ProfileError::SplitOutOfRange {
            train,
            holdout,
            total,
        }) => {
            assert_eq!(train, 3);
            assert_eq!(holdout, 1);
            assert_eq!(total, 3);
        }
        other => panic!("应报切分越界，得到 {:?}", other),
    }
}

#[test]
fn zero_holdout_chars_rejected() {
    let stream = sample_stream();
    let mut bad = input();
    bad.holdout_chars = 0;
    assert!(matches!(
        build_profile(&stream, &bad),
        Err(ProfileError::ZeroHoldoutChars)
    ));
}

#[test]
fn schema_has_expected_shape() {
    let schema = schemars::schema_for!(CorpusProfile);
    let value = serde_json::to_value(&schema).expect("schema json");
    let props = value
        .get("properties")
        .and_then(|v| v.as_object())
        .expect("根对象 properties");
    for key in [
        "schema",
        "corpus_id",
        "tokenizer",
        "split",
        "tokens",
        "ngram",
        "structure",
        "fingerprint",
    ] {
        assert!(props.contains_key(key), "缺少字段 {key}");
    }
    // schemars 0.8 默认把嵌套类型放在 `definitions`（1.0 起改名为 `$defs`）。
    let defs = value
        .get("$defs")
        .or_else(|| value.get("definitions"))
        .and_then(|v| v.as_object())
        .expect("definitions");
    for key in [
        "TokenStats",
        "NgramProfile",
        "NgramCeiling",
        "StructureStats",
        "SplitInfo",
    ] {
        assert!(defs.contains_key(key), "缺少定义 {key}");
    }
    let profile = build_profile(&sample_stream(), &input()).expect("profile");
    let json = serde_json::to_string(&profile).expect("序列化画像");
    assert!(json.contains("\"schema\":\"atlas.corpus_profile/1\""));
}
