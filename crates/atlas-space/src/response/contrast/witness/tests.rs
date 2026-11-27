use super::*;
use serde_json::json;

/// 最小可解析的 `atlas.bundle/2`：只补 `check_witness` 真正会读的部分。
/// 口径里刻意**只放上游产物实际记录的键** —— 这才是核对的输入。
fn bundle(extra: Value) -> Value {
    json!({
        "schema": SCHEMA_BUNDLE,
        "key": "measure.readout.nll",
        "kind": "scalar",
        "unit": "scalar",
        "axes": {},
        "caliber": {
            "estimator": "measure.nll",
            "rowset": "request:input_ids",
            "n": 1,
            "aggregation": "none",
            "scope": "n/a",
            "extra": extra,
        },
        "provenance": {
            "artifact": "upstream.json",
            "script": "python3 scripts/make_upstream.py",
            "model_hash": "sha256:model",
            "snapshot_id": "test-snapshot",
            "created": "2026-11-03T00:00:00Z",
        },
        "value": {"dtype": "f32", "shape": [1], "data_base64": "AAAAAAAAAAA="},
    })
}

/// 上游记录了逐行样本成员、eval_pos、调用序号、phase 与设备。
fn full_extra() -> Value {
    json!({
        "samples_per_pathway": {
            "lm_head": [{"index": 0, "token_sha256": "sha256:row0"}]
        },
        "eval_pos": [0, 1],
        "invocation_per_pathway": {"lm_head": 2},
        "phase": "decode",
        "cache_position": 5,
        "source_dtype": "float32",
        "device": "cpu",
    })
}

const FULL_DIGEST: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

fn pointer(digest: &str, schema: &str) -> ObservationWitness {
    ObservationWitness {
        artifact: "upstream.json".to_string(),
        digest: digest.to_string(),
        schema: schema.to_string(),
    }
}

/// **核心正向用例**：摘要、schema、口径全对 ⇒ 才允许写出见证。
/// 这是 Z1 的目的地：有见证的路径必须真的能走通。
#[test]
fn verified_when_digest_schema_and_caliber_all_match() {
    let value = bundle(full_extra());
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let check = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, None);
    let WitnessCheck::Verified(attested) = &check else {
        panic!("核对应通过，实际：{check:?}");
    };
    // 出处升到 witness —— 只有这一条路径能升。
    assert_eq!(attested.observation.origin, ContextOrigin::Witness);
    let witness = attested.observation.witness.as_ref().expect("见证必须写出");
    assert_eq!(witness.artifact, "upstream.json");
    assert_eq!(witness.digest, FULL_DIGEST);
    assert_eq!(witness.schema, SCHEMA_BUNDLE);
    // 见证只带上游实际记录的键。
    for key in ["samples", "eval_pos", "invocation", "phase", "cache_position"] {
        assert!(attested.attested.iter().any(|item| item == key), "缺 {key}: {:?}", attested.attested);
    }
    // 单通路时自动选中，不需要调用方点名。
    assert_eq!(attested.pathway.as_deref(), Some("lm_head"));
    assert!(check.is_verified());
}

/// 短摘要不能当见证：这是项目反复强调的硬规则。
#[test]
fn short_digest_is_insufficient_not_verified() {
    let value = bundle(full_extra());
    let artifact = UpstreamArtifact { path: "upstream.json", digest: "sha256:abc", value: &value };
    let check = check_witness(&pointer("sha256:abc", SCHEMA_BUNDLE), &artifact, None, None);
    assert!(matches!(check, WitnessCheck::Insufficient { .. }), "{check:?}");
    assert!(!check.is_verified());
    // 拒绝的同时必须说清缺什么。
    assert!(check.report_lines().iter().any(|line| line.contains("摘要")), "{:?}", check.report_lines());
}

/// 字节变了就不能沿用旧口径 ⇒ 冲突，且不得写见证。
#[test]
fn digest_mismatch_is_conflict() {
    let value = bundle(full_extra());
    let other = format!("sha256:{}", "1".repeat(64));
    let artifact = UpstreamArtifact { path: "upstream.json", digest: &other, value: &value };
    let check = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, None);
    match &check {
        WitnessCheck::Conflict { fields, detail } => {
            assert_eq!(fields, &vec!["digest".to_string()]);
            assert!(detail[0].contains("摘要不符"), "{detail:?}");
        }
        other => panic!("应为 Conflict，实际：{other:?}"),
    }
}

/// schema 不符同样是冲突：产物自己写的是什么就以什么为准。
#[test]
fn schema_mismatch_is_conflict() {
    let value = bundle(full_extra());
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let check = check_witness(&pointer(FULL_DIGEST, "atlas.something_else/1"), &artifact, None, None);
    assert!(matches!(check, WitnessCheck::Conflict { .. }), "{check:?}");
}

/// 产物没有逐行样本成员 ⇒ 没有「哪些行进了这次读数」的事实 ⇒ 输入不足。
#[test]
fn missing_row_members_is_insufficient() {
    let value = bundle(json!({"eval_pos": [0]}));
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let check = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, None);
    match &check {
        WitnessCheck::Insufficient { gaps } => {
            assert!(gaps.iter().any(|gap| gap.contains("逐行样本成员")), "{gaps:?}");
        }
        other => panic!("应为 Insufficient，实际：{other:?}"),
    }
}

/// 多通路时调用方必须点名用哪一条：不猜。
#[test]
fn ambiguous_pathway_requires_caller_choice() {
    let mut extra = full_extra();
    extra["samples_per_pathway"]["mlp"] = json!([{"index": 0, "token_sha256": "sha256:row0"}]);
    let value = bundle(extra);
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let check = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, None);
    match &check {
        WitnessCheck::Insufficient { gaps } => {
            assert!(gaps.iter().any(|gap| gap.contains("必须由调用方点名")), "{gaps:?}");
        }
        other => panic!("应为 Insufficient，实际：{other:?}"),
    }
    // 点名之后就通过。
    let chosen = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, Some("mlp"));
    assert!(chosen.is_verified(), "{chosen:?}");
}

/// 批次声明了而产物没记录的字段 ⇒ 属于未经核对的声明，拒绝升级。
#[test]
fn declared_but_absent_field_is_refused() {
    let value = bundle(json!({
        "samples": [{"index": 0, "token_sha256": "sha256:row0"}],
    }));
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let declared: ResponseObservation = serde_json::from_value(json!({
        "device": "cuda",
        "phase": "prefill",
    }))
    .expect("声明块可解析");
    let check = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, Some(&declared), None);
    assert!(!check.is_verified(), "产物没记录的声明不能升级：{check:?}");
}

/// `pointer_from_batch` 的三种读法：缺声明 / 声明不齐 / 声明齐全。
#[test]
fn pointer_reads_three_states() {
    let absent = ResponseBatch::from_json_value(&json!({
        "schema": "atlas.response/1", "model": {}, "spaces": [], "directions": [],
        "measurements": [], "baselines": [], "meta": {},
    }));
    if let Ok(batch) = absent {
        assert_eq!(pointer_from_batch(&batch), PointerRead::Absent);
    }
    // 缺字段 ⇒ Incomplete，并逐项点名。
    let mut value = json!({
        "schema": "atlas.response/1", "model": {}, "spaces": [], "directions": [],
        "measurements": [], "baselines": [],
        "meta": {POINTER_KEY: {"artifact": "a.json"}},
    });
    if let Ok(batch) = ResponseBatch::from_json_value(&value) {
        match pointer_from_batch(&batch) {
            PointerRead::Incomplete { gaps } => {
                assert!(gaps.iter().any(|gap| gap.contains("digest")), "{gaps:?}");
                assert!(gaps.iter().any(|gap| gap.contains("schema")), "{gaps:?}");
            }
            other => panic!("应为 Incomplete，实际：{other:?}"),
        }
    }
    value["meta"][POINTER_KEY] = json!({
        "artifact": "a.json", "digest": FULL_DIGEST, "schema": SCHEMA_BUNDLE,
    });
    if let Ok(batch) = ResponseBatch::from_json_value(&value) {
        assert!(matches!(pointer_from_batch(&batch), PointerRead::Declared(_)));
    }
}

/// 核对结论必须写进 `missing`：通过时也要说清见证了哪些键。
#[test]
fn report_lines_always_explain() {
    let value = bundle(full_extra());
    let artifact = UpstreamArtifact { path: "upstream.json", digest: FULL_DIGEST, value: &value };
    let ok = check_witness(&pointer(FULL_DIGEST, SCHEMA_BUNDLE), &artifact, None, None);
    assert!(!ok.report_lines().is_empty(), "通过也要有说明");
    let bad = check_witness(&pointer("sha256:abc", SCHEMA_BUNDLE), &artifact, None, None);
    assert!(!bad.report_lines().is_empty(), "拒绝更要有说明");
}
