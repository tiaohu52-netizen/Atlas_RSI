//! atlas-core 的契约往返与 schema 测试。

use super::*;
use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};

/// 往返测试的公共动作：序列化 → 反序列化 → 比对。
fn round_trip<T>(value: &T) -> T
where
    T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let text = serde_json::to_string(value).expect("序列化失败");
    serde_json::from_str(&text).expect("反序列化失败")
}

fn sample_axis() -> Axis {
    Axis {
        name: "layer".to_string(),
        labels: vec![
            Value::String("model.layers.0".to_string()),
            Value::from(1i64),
        ],
    }
}

fn sample_caliber() -> Caliber {
    Caliber {
        estimator: "atlas_forward.run_row".to_string(),
        rowset: "pool_compliant".to_string(),
        n: 32,
        aggregation: "mean_over_rows(mean_over_positions)".to_string(),
        scope: Scope::Train,
        extra: Map::new(),
    }
}

fn sample_provenance() -> Provenance {
    Provenance {
        artifact: Some("snapshots/ckpt2000/inner.eff_rank.json".to_string()),
        script: Some("python -m atlas_runtime.probes.inner --model bonsai2:2000".to_string()),
        model_hash: Some("abc123".to_string()),
        snapshot_id: Some("ckpt2000".to_string()),
        created: Some("2026-10-21T10:00:00+0800".to_string()),
        backend: None,
        code_version: None,
    }
}

fn sample_value_ref() -> ValueRef {
    ValueRef {
        dtype: DType::F64,
        shape: vec![2],
        data_base64: "AAAAAAAA".to_string(),
    }
}

fn sample_bundle() -> BundleMeta {
    let mut axes = BTreeMap::new();
    axes.insert("layer".to_string(), sample_axis());
    BundleMeta {
        schema: SCHEMA_BUNDLE.to_string(),
        level: None,
        key: "inner.eff_rank".to_string(),
        kind: BundleKind::Vector,
        unit: Unit::Count,
        axes,
        axis_of_dim: vec!["layer".to_string()],
        caliber: sample_caliber(),
        provenance: sample_provenance(),
        meta: Map::new(),
        reference: None,
        uncertainty: None,
        value: sample_value_ref(),
    }
}

fn sample_manifest() -> SnapshotManifest {
    let mut bundles = BTreeMap::new();
    bundles.insert(
        "inner.eff_rank".to_string(),
        Digest("aa3f0000000000000000000000000000000000000000000000000000000000".to_string()),
    );
    SnapshotManifest {
        schema: SCHEMA_SNAPSHOT.to_string(),
        snapshot_id: "ckpt2000".to_string(),
        created: "2026-10-21T10:00:00+0800".to_string(),
        model: Map::new(),
        n_bundles: 1,
        bundles,
    }
}

fn sample_scene() -> SceneSpec {
    SceneSpec {
        schema: SCHEMA_SCENE.to_string(),
        model: ModelSpec {
            name: "bonsai2".to_string(),
            class: Some("causal_lm".to_string()),
            n_params: 1_000_000,
            n_layers: 4,
            n_modules: Some(8),
            vocab: Some(32_000),
            is_moe: Some(false),
            n_experts: None,
            weight_hash: Some("abc123".to_string()),
            role_counts: Map::new(),
            dtype: Some("bf16".to_string()),
        },
        instances: vec![Instance {
            id: "attn.0".to_string(),
            kind: "slab".to_string(),
            role: "attention-like".to_string(),
            layer: 0,
            n_params: Some(1_000),
            transform: Transform {
                position: [0.0, 0.0, 0.0],
                scale: [1.0, 0.85, 0.16],
            },
            style: Style {
                color: [0.8, 0.8, 0.8],
                flow: Some("lateral".to_string()),
                opacity: Some(1.0),
            },
            provenance: SourceRef {
                source: "declaration.structure.layers[0]".to_string(),
                field: Some("params".to_string()),
                role: Some("attention-like".to_string()),
            },
        }],
        edges: vec![Edge {
            id: "residual.0".to_string(),
            from_id: "attn.0".to_string(),
            to_id: "attn.1".to_string(),
            kind: "residual".to_string(),
            weight: 1.0,
            provenance: SourceRef {
                source: "declaration.layers".to_string(),
                field: Some("adjacent_layers".to_string()),
                role: None,
            },
        }],
        fields: vec![Field {
            id: "inner.eff_rank".to_string(),
            kind: FieldKind::PerLayerVector,
            axis: FieldAxis::Names(vec!["layer".to_string()]),
            values: Value::Array(vec![Value::from(1i64), Value::from(2i64)]),
            labels: None,
            layer_ids: Some(vec![0, 1]),
            unit: Some("count".to_string()),
            caliber: None,
            meta: None,
            provenance: SourceRef {
                source: "snapshot.bundle[inner.eff_rank]".to_string(),
                field: None,
                role: None,
            },
        }],
        timeline: Timeline {
            model: "forward_pass".to_string(),
            duration_s: 12.0,
            depth: Depth {
                axis: "z".to_string(),
                n_layers: 4,
                driver: Some("inner.eff_rank".to_string()),
            },
            attention: None,
            params: None,
        },
        views: vec![View {
            id: "overview".to_string(),
            title: "整个模型".to_string(),
            what_it_says: "这是 bonsai2：4 层。".to_string(),
            camera: Some(Camera {
                dir: Some(vec![0.12, 0.17, 0.98]),
                pos: None,
                target: None,
            }),
            binds: vec!["attn.0".to_string()],
        }],
        mounts: vec![Card {
            name: "LoRA".to_string(),
            kind: "adapter".to_string(),
            plain: "挂了一个 LoRA。".to_string(),
            numbers: Some(vec![CardNumber {
                label: "rel_delta".to_string(),
                value: "0.12".to_string(),
            }]),
            series: None,
            caliber: None,
            source: Some(vec!["snapshot.bundle[mount.rel_delta@q4@joint]".to_string()]),
        }],
        internals: vec![],
    }
}

fn sample_request() -> WorkerRequest {
    WorkerRequest {
        version: Some(super::worker_protocol_version().to_string()),
        op: WorkerOp::Probe,
        probe: Some(ProbeKind::Inner),
        model: "bonsai2:2000".to_string(),
        adapter: Some(String::new()),
        rows: Some(vec!["row-id-1".to_string(), "row-id-2".to_string()]),
        cut: Some(256),
        rowset: Some("pool_compliant".to_string()),
        plan: None,
        extensions: Default::default(),
    }
}

#[test]
fn axis_round_trip() {
    let axis = sample_axis();
    assert_eq!(round_trip(&axis), axis);
}

#[test]
fn caliber_round_trip() {
    let caliber = sample_caliber();
    assert_eq!(round_trip(&caliber), caliber);
}

#[test]
fn provenance_round_trip() {
    let provenance = sample_provenance();
    assert_eq!(round_trip(&provenance), provenance);
}

#[test]
fn value_ref_round_trip() {
    let value = sample_value_ref();
    assert_eq!(round_trip(&value), value);
    // f64 × 2 个 = 16 字节
    assert_eq!(value.expected_byte_len(), Some(16));
}

#[test]
fn legacy_schema_ids_map_to_their_kind() {
    assert_eq!(kind_of_schema("atlas.bundle/1"), Some("bundle"));
    assert_eq!(kind_of_schema("atlas.snapshot/1"), Some("snapshot"));
}

#[test]
fn bundle_round_trip() {
    let bundle = sample_bundle();
    assert_eq!(round_trip(&bundle), bundle);
    assert!(bundle.axis("layer").is_some());
    assert!(bundle.axis("nope").is_none());
}

#[test]
fn snapshot_manifest_round_trip() {
    let manifest = sample_manifest();
    assert_eq!(round_trip(&manifest), manifest);
}

#[test]
fn scene_round_trip() {
    let scene = sample_scene();
    assert_eq!(round_trip(&scene), scene);
}

#[test]
fn worker_request_round_trip() {
    let request = sample_request();
    assert_eq!(round_trip(&request), request);
    // 协议里 adapter 为空串即「不挂」
    assert!(request.adapter_spec().is_none());
}

#[test]
fn worker_response_round_trip() {
    let bundle = WorkerResponse::Bundle(Box::new(sample_bundle()));
    let done = WorkerResponse::Done(DoneInfo {
        output: None,
        n_rows: Some(32),
        n_skipped: Some(0),
        n_errors: Some(0),
        elapsed_sec: Some(12.3),
        peak_alloc_gib: Some(52.1),
        n_forward: None,
        hits: None,
        seed: None,
        device: None,
        dtype: None,
        model_digest: None,
        peak_memory_bytes: None,
        ir_digest: None,
        ir_missing: None,
        status: None,
        refs: Default::default(),
    });
    let error = WorkerResponse::Error(ErrorInfo {
        error_type: "ValueError".to_string(),
        message: "boom".to_string(),
        location: Some("probe inner / row 12".to_string()),
        hint: Some("检查行集".to_string()),
        refs: Default::default(),
    });
    assert_eq!(round_trip(&bundle), bundle);
    assert_eq!(round_trip(&done), done);
    assert_eq!(round_trip(&error), error);
}

#[test]
fn worker_response_shapes_match_protocol() {
    let done = WorkerResponse::Done(DoneInfo {
        output: None,
        n_rows: Some(32),
        n_skipped: Some(0),
        n_errors: Some(0),
        elapsed_sec: Some(12.3),
        peak_alloc_gib: Some(52.1),
        n_forward: None,
        hits: None,
        seed: None,
        device: None,
        dtype: None,
        model_digest: None,
        peak_memory_bytes: None,
        ir_digest: None,
        ir_missing: None,
        status: None,
        refs: Default::default(),
    });
    assert_eq!(
        serde_json::to_string(&done).unwrap(),
        r#"{"done":{"n_rows":32,"n_skipped":0,"n_errors":0,"elapsed_sec":12.3,"peak_alloc_gib":52.1}}"#
    );

    let error = WorkerResponse::Error(ErrorInfo {
        error_type: "ValueError".to_string(),
        message: "boom".to_string(),
        location: Some("probe inner / row 12".to_string()),
        hint: None,
        refs: Default::default(),
    });
    let text = serde_json::to_string(&error).unwrap();
    assert!(
        text.starts_with(r#"{"error":{"type":"ValueError""#),
        "实际: {text}"
    );

    // bundle 也不能多包一层：协议 §1.2 的形状是 {"bundle": {<字段>}}。
    let bundle = WorkerResponse::Bundle(Box::new(sample_bundle()));
    let text = serde_json::to_string(&bundle).unwrap();
    assert!(text.starts_with(r#"{"bundle":{"schema":"#), "实际: {text}");
    assert!(
        !text.starts_with(r#"{"bundle":{"bundle":"#),
        "bundle 被多包了一层"
    );
}

#[test]
fn protocol_message_round_trip() {
    let request = ProtocolMessage::Request(sample_request());
    assert_eq!(round_trip(&request), request);

    let response = ProtocolMessage::Response(WorkerResponse::Bundle(Box::new(sample_bundle())));
    assert_eq!(round_trip(&response), response);
}

#[test]
fn protocol_line_parses_into_request() {
    // 协议 §1.1 的原始请求行
    let line = r#"{"op":"probe","probe":"inner","model":"bonsai2:2000","adapter":"","rows":["row-id-1","row-id-2"],"cut":256,"rowset":"pool_compliant"}"#;
    let parsed: ProtocolMessage = serde_json::from_str(line).unwrap();
    match parsed {
        ProtocolMessage::Request(request) => {
            assert_eq!(request.op, WorkerOp::Probe);
            assert_eq!(request.probe, Some(ProbeKind::Inner));
            assert_eq!(request.cut, Some(256));
        }
        other => panic!("不该解析成响应: {other:?}"),
    }
}

#[test]
fn protocol_line_parses_into_response() {
    // 协议 §1.2 的原始响应行
    let line = r#"{"error":{"type":"ValueError","message":"boom","where":"probe inner / row 12","hint":"检查行集"}}"#;
    let parsed: ProtocolMessage = serde_json::from_str(line).unwrap();
    match parsed {
        ProtocolMessage::Response(WorkerResponse::Error(error)) => {
            assert_eq!(error.error_type, "ValueError");
            assert_eq!(error.location.as_deref(), Some("probe inner / row 12"));
        }
        other => panic!("不该解析成请求: {other:?}"),
    }
}

#[test]
fn schema_bundle_contains_key_fields() {
    let text = schema_of("bundle").to_string();
    for key in ["caliber", "provenance", "axes", "value", "key", "unit"] {
        assert!(text.contains(key), "bundle schema 里找不到 {key}");
    }
}

#[test]
fn schema_snapshot_contains_bundles() {
    let text = schema_of("snapshot").to_string();
    for key in ["bundles", "snapshot_id", "n_bundles"] {
        assert!(text.contains(key), "snapshot schema 里找不到 {key}");
    }
}

#[test]
fn schema_scene_contains_sections() {
    let text = schema_of("scene").to_string();
    for key in [
        "instances",
        "edges",
        "fields",
        "timeline",
        "views",
        "mounts",
        "internals",
    ] {
        assert!(text.contains(key), "scene schema 里找不到 {key}");
    }
}

#[test]
fn schema_protocol_contains_op() {
    let text = schema_of("protocol").to_string();
    assert!(text.contains("\"op\""), "protocol schema 里找不到 op");
    for key in ["bundle", "done", "error"] {
        assert!(text.contains(key), "protocol schema 里找不到 {key}");
    }
}

#[test]
fn schema_of_unknown_kind_is_error_data() {
    let value = schema_of("nope");
    assert!(value.get("error").is_some(), "未知 kind 应当回错误数据");
    assert!(try_schema_of("nope").is_err());
}

#[test]
fn all_kinds_generate_schema() {
    for kind in SCHEMA_KINDS {
        let value = try_schema_of(kind).expect("生成 schema 失败");
        assert!(value.get("properties").is_some() || value.get("anyOf").is_some());
    }
}

#[test]
fn schema_versions_match_protocol() {
    assert_eq!(SCHEMA_BUNDLE, "atlas.bundle/2");
    assert_eq!(SCHEMA_SCENE, "atlas.scene/1");
    assert_eq!(SCHEMA_PROTOCOL, "atlas.protocol/1");
}

#[test]
fn narration_contract_enforces_tiers_and_canonical_evidence() {
    use crate::dynamics::{
        EvidenceDigest, NarrationPrecision, NarrationReading, NarrationStatus,
    };
    let card: NarrationReading = serde_json::from_value(serde_json::json!({
        "subject": "receipt",
        "evidence_digest": "sha256:24d0154a95eea52976fc5653cf390cea2a0011b76071006e1d13d7973c91e52c",
        "precision": "P1",
        "status": "undetermined",
        "title": "缺参照，结论未定",
        "body": "两次读数口径不同，不可比。",
        "conditions": {"model": "fixture", "session": "s-1"},
        "next": "atlas check <回执.json>"
    }))
    .expect("valid narration card");
    assert!(card.validate().is_ok());
    assert_eq!(card.precision, NarrationPrecision::P1);
    assert_eq!(card.status, NarrationStatus::Undetermined);
    assert!(!card.verified, "agent-authored cards start unverified");
    assert_eq!(card.evidence_digest.as_str().len(), 71);

    let mut contradictory = card.clone();
    contradictory.precision = NarrationPrecision::P3;
    contradictory.status = NarrationStatus::Certified;
    assert!(contradictory.validate().is_err());

    assert!(EvidenceDigest::parse("deadbeef").is_err());
    assert!(EvidenceDigest::parse("sha256:ABCDEF").is_err());
    assert!(serde_json::from_value::<NarrationReading>(serde_json::json!({
        "subject": "receipt",
        "evidence_digest": "sha256:24d0154a95eea52976fc5653cf390cea2a0011b76071006e1d13d7973c91e52c",
        "precision": "P9",
        "status": "undetermined",
        "title": "t",
        "body": "b"
    }))
    .is_err());
}

#[test]
fn done_status_slot_is_typed_and_stays_optional() {
    // 老回执（没有 status）：行为不变，线上形状也不多出这个键。
    let legacy: WorkerResponse = serde_json::from_str(r#"{"done":{"n_rows":32}}"#).unwrap();
    match legacy {
        WorkerResponse::Done(done) => {
            assert_eq!(done.status, None);
            assert!(!serde_json::to_string(&done).unwrap().contains("status"));
        }
        other => panic!("不该解析成别的响应: {other:?}"),
    }

    // 新回执：状态进类型化槽位，不再被 serde 静默丢弃。
    let declared: WorkerResponse =
        serde_json::from_str(r#"{"done":{"status":"needs_backend","n_forward":0}}"#).unwrap();
    match declared {
        WorkerResponse::Done(done) => {
            assert_eq!(done.status.as_deref(), Some("needs_backend"));
            assert_eq!(done.n_forward, Some(0));
            let text = serde_json::to_string(&done).unwrap();
            assert!(text.contains(r#""status":"needs_backend""#), "{text}");
        }
        other => panic!("不该解析成别的响应: {other:?}"),
    }
}

#[test]
fn done_status_vocabulary_lives_in_the_data_file() {
    let contract = worker_protocol_contract();
    let words = contract["tables"]["done_statuses"]["value"]
        .as_array()
        .expect("done_statuses 必须是数组");
    let names: Vec<&str> = words.iter().filter_map(|word| word.as_str()).collect();
    for required in ["ready", "needs_backend", "undetermined", "missing", "error"] {
        assert!(names.contains(&required), "收尾状态词表缺 {required}：{names:?}");
    }
    // 映射表覆盖整个词表：不认识的词不许悄悄变成 ready。
    let map = contract["tables"]["done_status_step_map"]["value"]
        .as_object()
        .expect("done_status_step_map 必须是对象");
    for word in &names {
        assert!(map.contains_key(*word), "收尾状态到步骤状态的映射缺 {word}");
    }
    // 「没测出来」的几态都不许映到 ready。
    for word in ["needs_backend", "undetermined", "missing", "error"] {
        assert_ne!(map[word].as_str(), Some("ready"), "{word} 不许折成 ready");
    }
}
