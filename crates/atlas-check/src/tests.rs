//! atlas-check 的契约、规则与报告测试。

use crate::rules::bundle::b64_decode;
use crate::rules::*;

use super::*;

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// 标准 base64 编码 —— 只在测试里用（生产侧只解码）。
fn b64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((triple >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((triple >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((triple >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(triple & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// f64 的 little-endian 字节（PROTOCOL §1.2：numpy.tobytes 的等价物）。
fn f64_le(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::new();
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn sample_bundle() -> atlas_core::BundleMeta {
    let mut axes = BTreeMap::new();
    axes.insert(
        "layer".to_string(),
        atlas_core::Axis {
            name: "layer".to_string(),
            labels: vec![json!("model.layers.0"), json!("model.layers.1")],
        },
    );
    atlas_core::BundleMeta {
        schema: atlas_core::SCHEMA_BUNDLE.to_string(),
        key: "inner.eff_rank".to_string(),
        kind: atlas_core::BundleKind::Vector,
        level: None,
        unit: atlas_core::Unit::Count,
        axes,
        axis_of_dim: vec!["layer".to_string()],
        caliber: atlas_core::Caliber {
            estimator: "atlas_forward.run_row".to_string(),
            rowset: "pool_compliant".to_string(),
            n: 32,
            aggregation: "mean_over_rows(mean_over_positions)".to_string(),
            scope: atlas_core::Scope::Train,
            extra: serde_json::Map::new(),
        },
        provenance: atlas_core::Provenance {
            artifact: Some("snapshots/ckpt2000/inner.eff_rank.json".to_string()),
            script: Some("python -m atlas_runtime.probes.inner --model bonsai2:2000".to_string()),
            model_hash: Some("abc123".to_string()),
            snapshot_id: Some("ckpt2000".to_string()),
            created: Some("2026-10-21T10:00:00+0800".to_string()),
            backend: None,
            code_version: None,
        },
        meta: serde_json::Map::new(),
        reference: None,
        uncertainty: None,
        value: atlas_core::ValueRef {
            dtype: atlas_core::DType::F64,
            shape: vec![2],
            data_base64: b64_encode(&f64_le(&[1.0, 2.0])),
        },
    }
}

fn sample_scene() -> atlas_core::SceneSpec {
    let make_instance = |id: &str, layer: u64, z: f64| atlas_core::Instance {
        id: id.to_string(),
        kind: "slab".to_string(),
        role: "attention-like".to_string(),
        layer,
        n_params: Some(1_000),
        transform: atlas_core::Transform {
            position: [0.0, 0.0, z],
            scale: [1.0, 0.85, 0.16],
        },
        style: atlas_core::Style {
            color: [0.8, 0.8, 0.8],
            flow: Some("lateral".to_string()),
            opacity: Some(1.0),
        },
        provenance: atlas_core::SourceRef {
            source: format!("declaration.structure.layers[{layer}]"),
            field: Some("params".to_string()),
            role: Some("attention-like".to_string()),
        },
    };
    let make_edge = |id: &str, from: &str, to: &str| atlas_core::Edge {
        id: id.to_string(),
        from_id: from.to_string(),
        to_id: to.to_string(),
        kind: "residual".to_string(),
        weight: 1.0,
        provenance: atlas_core::SourceRef {
            source: "declaration.layers".to_string(),
            field: Some("adjacent_layers".to_string()),
            role: None,
        },
    };
    atlas_core::SceneSpec {
        schema: atlas_core::SCHEMA_SCENE.to_string(),
        model: atlas_core::ModelSpec {
            name: "bonsai2".to_string(),
            class: Some("causal_lm".to_string()),
            n_params: 1_000_000,
            n_layers: 2,
            n_modules: Some(8),
            vocab: Some(32_000),
            is_moe: Some(false),
            n_experts: None,
            weight_hash: Some("abc123".to_string()),
            role_counts: serde_json::Map::new(),
            dtype: Some("bf16".to_string()),
        },
        instances: vec![
            make_instance("attn.0", 0, 0.0),
            make_instance("attn.1", 1, 5.0),
            make_instance("attn.2", 1, 10.0),
        ],
        edges: vec![
            make_edge("residual.0", "attn.0", "attn.1"),
            make_edge("residual.1", "attn.1", "attn.2"),
            make_edge("residual.2", "attn.0", "attn.2"),
        ],
        fields: vec![atlas_core::Field {
            id: "inner.eff_rank".to_string(),
            kind: atlas_core::FieldKind::PerLayerVector,
            axis: atlas_core::FieldAxis::Names(vec!["layer".to_string()]),
            values: json!([1, 2]),
            labels: None,
            layer_ids: Some(vec![0, 1]),
            unit: Some("count".to_string()),
            caliber: None,
            meta: None,
            provenance: atlas_core::SourceRef {
                source: "probe.inner".to_string(),
                field: Some("eff_rank".to_string()),
                role: None,
            },
        }],
        timeline: atlas_core::Timeline {
            model: "forward_pass".to_string(),
            duration_s: 2.0,
            depth: atlas_core::Depth {
                axis: "z".to_string(),
                n_layers: 2,
                driver: Some("inner.eff_rank".to_string()),
            },
            attention: None,
            params: None,
        },
        views: vec![atlas_core::View {
            id: "view.overview".to_string(),
            title: "总览".to_string(),
            what_it_says: "从深度方向看每一层".to_string(),
            camera: None,
            binds: vec!["attn.0".to_string()],
        }],
        mounts: Vec::new(),
        internals: Vec::new(),
    }
}

fn sample_snapshot() -> atlas_core::SnapshotManifest {
    let mut bundles = BTreeMap::new();
    bundles.insert(
        "inner.eff_rank".to_string(),
        atlas_core::Digest(
            "aa3f0000000000000000000000000000000000000000000000000000000000".to_string(),
        ),
    );
    atlas_core::SnapshotManifest {
        schema: atlas_core::SCHEMA_SNAPSHOT.to_string(),
        snapshot_id: "ckpt2000".to_string(),
        created: "2026-10-21T10:00:00+0800".to_string(),
        model: serde_json::Map::new(),
        n_bundles: 1,
        bundles,
    }
}

fn bundle_json() -> Value {
    serde_json::to_value(sample_bundle()).expect("样例 bundle 序列化失败")
}

fn scene_json() -> Value {
    serde_json::to_value(sample_scene()).expect("样例 scene 序列化失败")
}

fn snapshot_json() -> Value {
    serde_json::to_value(sample_snapshot()).expect("样例 snapshot 序列化失败")
}

/// 协议层的合法 done 行 —— 用 atlas-core 的类型构造，保证线上形状只有一层。
fn sample_done_line() -> Value {
    serde_json::to_value(atlas_core::WorkerResponse::Done(atlas_core::DoneInfo {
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
    }))
    .expect("样例 done 行序列化失败")
}

/// 协议层的合法 error 行 —— location 在线上是 where。
fn sample_error_line() -> Value {
    serde_json::to_value(atlas_core::WorkerResponse::Error(atlas_core::ErrorInfo {
        error_type: "ValueError".to_string(),
        message: "boom".to_string(),
        location: Some("probe inner / row 12".to_string()),
        hint: Some("检查 rowset".to_string()),
        refs: Default::default(),
    }))
    .expect("样例 error 行序列化失败")
}

/// 取报告里某条规则的项。
fn entry_of<'a>(report: &'a CheckReport, rule_id: &str) -> &'a CheckEntry {
    report
        .checks
        .iter()
        .find(|entry| entry.name.ends_with(rule_id))
        .unwrap_or_else(|| panic!("报告里没有规则 {rule_id}"))
}

/// 断言：规则被触发，且每条消息都含注册表里的阈值与修法。
fn assert_rule_fired(report: &CheckReport, rule_id: &str) {
    let entry = entry_of(report, rule_id);
    assert!(!entry.ok, "规则 {rule_id} 应该被触发");
    assert!(!entry.details.is_empty(), "规则 {rule_id} 被触发但没有消息");
    let rule = rule_by_id(rule_id).unwrap_or_else(|| panic!("规则 {rule_id} 没注册"));
    for detail in &entry.details {
        assert!(
            detail.contains(&rule.threshold),
            "消息缺阈值「{}」：{detail}",
            rule.threshold
        );
        assert!(
            detail.contains(&rule.remediation),
            "消息缺修法「{}」：{detail}",
            rule.remediation
        );
    }
}

/// 断言：除指定规则外，其它规则都没被触发（负例只坏一处）。
fn assert_others_quiet(report: &CheckReport, rule_id: &str) {
    for entry in &report.checks {
        if !entry.name.starts_with("lint:") && !entry.name.starts_with("infer:") {
            continue;
        }
        if entry.name.ends_with(rule_id) {
            continue;
        }
        assert!(
            entry.ok,
            "规则 {} 不该被触发：{:?}",
            entry.name, entry.details
        );
    }
}

/// 断言：语义层与反推层的规则都没被触发。
fn assert_lint_and_infer_quiet(report: &CheckReport) {
    for entry in &report.checks {
        if !entry.name.starts_with("lint:") && !entry.name.starts_with("infer:") {
            continue;
        }
        assert!(
            entry.ok,
            "规则 {} 不该被触发：{:?}",
            entry.name, entry.details
        );
    }
}

// ---- 合法样例 ----

#[test]
fn legal_bundle_passes_every_layer() {
    let report = check_artifact(KIND_BUNDLE, &bundle_json());
    assert_lint_and_infer_quiet(&report);
    let contract = entry_of(&report, "contract:bundle");
    #[cfg(feature = "contract")]
    assert!(contract.ok, "契约层不该报错：{:?}", contract.details);
    #[cfg(not(feature = "contract"))]
    assert!(
        !contract.ok,
        "没有 jsonschema 依赖时契约层必须显式降级，不许假装通过"
    );
}

#[test]
fn legal_scene_passes_every_layer() {
    let report = check_artifact(KIND_SCENE, &scene_json());
    assert_lint_and_infer_quiet(&report);
}

#[test]
fn legal_snapshot_passes_every_layer() {
    let report = check_artifact(KIND_SNAPSHOT, &snapshot_json());
    assert_lint_and_infer_quiet(&report);
}

// ---- 每条规则一个负例 ----

fn manifest_json() -> Value {
    json!({
        "schema": "atlas.model_manifest/1",
        "name": "SmolLM2-135M",
        "class": "LlamaForCausalLM",
        "n_params": 110_000_000,
        "n_modules": 200,
        "n_layers": 5,
        "roles": {"attn": ["layers.0.self_attn.q_proj.weight"], "mlp": ["layers.0.mlp.gate_proj.weight"]},
        "role_params": {"attn": 50_000_000, "mlp": 60_000_000},
        "structure": {"layers": [{"index": 0, "params": 1_000}], "unmapped": [], "n_unmapped": 0},
        "weight_hash": "80521b40281d6ce7"
    })
}

#[test]
fn legal_model_manifest_passes_every_layer() {
    assert_lint_and_infer_quiet(&check_artifact(KIND_MODEL_MANIFEST, &manifest_json()));
}

/// 每条规则一个负例：清单的 `roles` 与 `role_params` 少了一边，必须被点名。
///
/// 这条以前**不可能红**：同一份产物挂着 `atlas.declaration/2`，注册表按 legacy 识别，
/// `atlas check` 直接宣布「没有 Rust 类型契约，未做字段级校验」。
#[test]
fn negative_manifest_roles_without_matching_params() {
    let mut artifact = manifest_json();
    artifact["role_params"] = json!({"attn": 50_000_000});
    let report = check_artifact(KIND_MODEL_MANIFEST, &artifact);
    assert_rule_fired(&report, ID_MANIFEST_CONSISTENCY);
    assert_others_quiet(&report, ID_MANIFEST_CONSISTENCY);
    assert!(
        entry_of(&report, ID_MANIFEST_CONSISTENCY)
            .details
            .iter()
            .any(|detail| detail.contains("role_params 没有对应条目")),
        "{:?}", entry_of(&report, ID_MANIFEST_CONSISTENCY).details
    );

    // 未归入的张量：计数与列表不一致就是撒谎。
    let mut unmapped = manifest_json();
    unmapped["structure"]["unmapped"] = json!(["layers.0.unknown"]);
    let report = check_artifact(KIND_MODEL_MANIFEST, &unmapped);
    assert!(
        entry_of(&report, ID_MANIFEST_CONSISTENCY)
            .details
            .iter()
            .any(|detail| detail.contains("unmapped 列了 1 条")),
        "{:?}", entry_of(&report, ID_MANIFEST_CONSISTENCY).details
    );
}

#[test]
fn negative_axis_labels_length_mismatch() {
    let mut artifact = bundle_json();
    artifact["axes"]["layer"]["labels"] = json!(["model.layers.0"]);
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_AXIS_LABELS);
    assert_others_quiet(&report, ID_AXIS_LABELS);
}

#[test]
fn negative_value_base64_undecodable() {
    let mut artifact = bundle_json();
    artifact["value"]["data_base64"] = json!("!!! not base64 !!!");
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_VALUE_BASE64);
    assert_others_quiet(&report, ID_VALUE_BASE64);
}

#[test]
fn negative_value_bytes_mismatch_shape() {
    let mut artifact = bundle_json();
    // 少一个 f64：解码 8 字节，shape 说的是 2 个元素 = 16 字节。
    artifact["value"]["data_base64"] = json!(b64_encode(&f64_le(&[1.0])));
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_VALUE_BYTES);
    assert_others_quiet(&report, ID_VALUE_BYTES);
}

#[test]
fn negative_infinite_value_present() {
    let mut artifact = bundle_json();
    artifact["value"]["data_base64"] = json!(b64_encode(&f64_le(&[1.0, f64::INFINITY])));
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_NO_INF);
    assert_others_quiet(&report, ID_NO_INF);
}

#[test]
fn negative_caliber_n_is_zero() {
    let mut artifact = bundle_json();
    artifact["caliber"]["n"] = json!(0);
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_CALIBER_N);
    assert_others_quiet(&report, ID_CALIBER_N);
}

#[test]
fn negative_provenance_script_empty() {
    let mut artifact = bundle_json();
    artifact["provenance"]["script"] = json!("");
    let report = check_artifact(KIND_BUNDLE, &artifact);
    assert_rule_fired(&report, ID_SCRIPT);
    assert_others_quiet(&report, ID_SCRIPT);
}

#[test]
fn reading_with_no_source_or_only_a_snapshot_can_be_read_and_checked() {
    let mut artifact = bundle_json();
    artifact.as_object_mut().unwrap().remove("provenance");
    assert!(check_artifact(KIND_BUNDLE, &artifact).ok);
    artifact["provenance"] = json!({"snapshot_id": "my snapshot"});
    let reading: atlas_core::BundleMeta = serde_json::from_value(artifact.clone()).unwrap();
    assert_eq!(serde_json::to_value(reading).unwrap()["provenance"], artifact["provenance"]);
    assert!(check_artifact(KIND_BUNDLE, &artifact).ok);
}

#[test]
fn negative_instance_zero_scale() {
    let mut artifact = scene_json();
    artifact["instances"][2]["transform"]["scale"] = json!([0.0, 0.0, 0.0]);
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_INSTANCE_SCALE);
    assert_others_quiet(&report, ID_INSTANCE_SCALE);
}

#[test]
fn negative_field_layer_ids_length_mismatch() {
    let mut artifact = scene_json();
    artifact["fields"][0]["layer_ids"] = json!([0]);
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_FIELD_LAYER_IDS);
    assert_others_quiet(&report, ID_FIELD_LAYER_IDS);
}

#[test]
fn negative_edge_endpoint_missing_instance() {
    let mut artifact = scene_json();
    // attn.2 仍被 residual.2 引用 ⇒ 只有「悬空端点」这一条坏。
    artifact["edges"][1]["to"] = json!("attn.999");
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_EDGE_ENDPOINT);
    assert_others_quiet(&report, ID_EDGE_ENDPOINT);
}

#[test]
fn negative_instance_bbox_overlap() {
    let mut artifact = scene_json();
    // 把 attn.1 挪到 z=0 ⇒ 与 attn.0 完全重叠。
    artifact["instances"][1]["transform"]["position"] = json!([0.0, 0.0, 0.0]);
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_BBOX);
    assert_others_quiet(&report, ID_BBOX);
}

#[test]
fn negative_instance_not_referenced_by_any_edge() {
    let mut artifact = scene_json();
    // 只留第一条边 ⇒ attn.2 成了孤立实例。
    artifact["edges"] = json!([
        {
            "id": "residual.0",
            "from": "attn.0",
            "to": "attn.1",
            "kind": "residual",
            "weight": 1.0,
            "provenance": { "source": "declaration.layers" }
        }
    ]);
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_COVERAGE);
    assert_others_quiet(&report, ID_COVERAGE);
}

#[test]
fn negative_depth_smaller_than_actual_layers() {
    let mut artifact = scene_json();
    // 实例跑到第 9 层，声明只有 2 层。
    artifact["instances"][2]["layer"] = json!(9);
    let report = check_artifact(KIND_SCENE, &artifact);
    assert_rule_fired(&report, ID_DEPTH);
    assert_others_quiet(&report, ID_DEPTH);
}

#[test]
fn negative_snapshot_n_bundles_mismatch() {
    let mut artifact = snapshot_json();
    artifact["n_bundles"] = json!(2);
    let report = check_artifact(KIND_SNAPSHOT, &artifact);
    assert_rule_fired(&report, ID_N_BUNDLES);
    assert_others_quiet(&report, ID_N_BUNDLES);
}

// ---- 协议行（NDJSON 一行）的形状 ----

#[test]
fn protocol_line_has_exactly_one_layer() {
    let line = sample_done_line();
    assert!(line.get("done").is_some(), "done 行顶层必须有 done 键");
    assert!(
        line["done"].get("n_rows").is_some(),
        "done 行必须只有一层：{line}"
    );
    assert!(
        line["done"].get("done").is_none(),
        "done 行不能多包一层：{line}"
    );

    let report = check_artifact(KIND_PROTOCOL, &line);
    assert_lint_and_infer_quiet(&report);
    let contract = entry_of(&report, "contract:protocol");
    #[cfg(feature = "contract")]
    assert!(contract.ok, "契约层不该报错：{:?}", contract.details);
}

#[test]
fn protocol_error_line_uses_where_key() {
    let line = sample_error_line();
    assert!(
        line["error"].get("where").is_some(),
        "出错位置的线上键名是 where：{line}"
    );
    assert!(
        line["error"].get("location").is_none(),
        "location 不是线上键名：{line}"
    );
    let report = check_artifact(KIND_PROTOCOL, &line);
    assert_lint_and_infer_quiet(&report);
}

#[test]
fn negative_protocol_response_double_wrapped() {
    // {"done": {"done": {...}}} —— externally tagged 的 struct 变体正是这个形状。
    let artifact = json!({
        "done": {
            "done": { "n_rows": 32, "n_skipped": 0, "n_errors": 0 }
        }
    });
    let report = check_artifact(KIND_PROTOCOL, &artifact);
    assert_rule_fired(&report, ID_PROTO_SINGLE_LAYER);
    assert_others_quiet(&report, ID_PROTO_SINGLE_LAYER);
}

#[test]
fn negative_protocol_line_flattened() {
    // 少一层：内容直接摊在顶层，没有 bundle/done/error 键。
    let artifact = json!({ "n_rows": 32, "n_skipped": 0, "n_errors": 0 });
    let report = check_artifact(KIND_PROTOCOL, &artifact);
    assert_rule_fired(&report, ID_PROTO_TOP_KEY);
    assert_others_quiet(&report, ID_PROTO_TOP_KEY);
}

#[test]
fn negative_protocol_error_uses_location_key() {
    let artifact = json!({
        "error": {
            "type": "ValueError",
            "message": "boom",
            "location": "probe inner / row 12"
        }
    });
    let report = check_artifact(KIND_PROTOCOL, &artifact);
    assert_rule_fired(&report, ID_PROTO_ERROR_WHERE);
    assert_others_quiet(&report, ID_PROTO_ERROR_WHERE);
}

// ---- 正例与其它契约 ----

#[test]
fn nan_value_is_allowed() {
    let mut artifact = bundle_json();
    artifact["value"]["data_base64"] = json!(b64_encode(&f64_le(&[1.0, f64::NAN])));
    let report = check_artifact(KIND_BUNDLE, &artifact);
    let entry = entry_of(&report, ID_NO_INF);
    assert!(
        entry.ok,
        "NaN 是允许的（该单元确实没有值）：{:?}",
        entry.details
    );
}

#[test]
fn auto_detect_picks_the_right_layer() {
    // bundle：契约层认得 schema，bundle 的规则在跑。
    let report = check_artifact_auto(&bundle_json());
    assert!(report
        .checks
        .iter()
        .any(|entry| entry.name == "contract:bundle"));
    assert!(report
        .checks
        .iter()
        .any(|entry| entry.name == "lint:bundle.axis_labels_match_shape"));

    // 推不出种类 ⇒ 明确未执行，不崩、不假装通过。
    let report = check_artifact_auto(&json!({"foo": 1}));
    assert!(!report.ok, "推不出种类时不能报通过");
    assert_eq!(report.checks[0].name, "contract:unknown:unverified");
    assert!(report.checks[0]
        .details
        .iter()
        .any(|d| d.contains("未执行")));
}

#[test]
fn unknown_kind_is_unverified_without_panic() {
    let report = check_artifact("no_such_kind", &json!({}));
    let contract = report
        .checks
        .iter()
        .find(|entry| entry.name == "contract:no_such_kind:unverified")
        .expect("应该有契约层的未执行项");
    assert!(!contract.ok, "未执行不等于通过");
    assert!(
        contract.details.iter().any(|d| d.contains("未执行")),
        "未执行必须明确告警：{:?}",
        contract.details
    );
    assert!(!report.ok, "未执行时整体不能报通过");
}

#[test]
fn every_rule_message_carries_threshold_and_remediation() {
    for rule in rules() {
        assert!(
            !rule.threshold.trim().is_empty(),
            "规则 {} 缺少适用条件：{}",
            rule.id,
            rule.threshold
        );
        assert!(
            !rule.remediation.trim().is_empty(),
            "规则 {} 没有修法",
            rule.id
        );
        let message = format_message(&rule.threshold, &rule.remediation, "somewhere");
        assert!(message.contains(&rule.threshold), "消息缺阈值：{message}");
        assert!(message.contains(&rule.remediation), "消息缺修法：{message}");
    }
}

#[test]
fn registry_is_enumerable_and_filterable() {
    let all = rules();
    assert!(all.len() >= 10, "规则表不该这么小：{}", all.len());
    let bundle_rules = rules_for_kind(KIND_BUNDLE);
    assert!(!bundle_rules.is_empty(), "bundle 至少得有几条规则");
    for rule in &bundle_rules {
        assert!(
            rule.kind == KIND_BUNDLE || rule.kind == KIND_ANY,
            "过滤串了：{} / {}",
            rule.id,
            rule.kind
        );
    }
    assert!(rule_by_id(ID_AXIS_LABELS).is_some());
    assert!(rule_by_id("no.such.rule").is_none());
    let mut ids: Vec<&str> = all.iter().map(|rule| rule.id.as_str()).collect();
    ids.sort_unstable();
    let unique = ids.len();
    ids.dedup();
    assert_eq!(unique, ids.len(), "规则 id 必须唯一");
}

#[test]
fn report_is_machine_readable() {
    let report = check_artifact(KIND_BUNDLE, &bundle_json());
    let value = serde_json::to_value(&report).expect("报告序列化失败");
    assert!(value.get("ok").and_then(|v| v.as_bool()).is_some());
    let checks = value
        .get("checks")
        .and_then(|v| v.as_array())
        .expect("checks 必须是数组");
    assert!(!checks.is_empty());
    for check in checks {
        assert!(check.get("name").and_then(|v| v.as_str()).is_some());
        assert!(check.get("ok").and_then(|v| v.as_bool()).is_some());
        assert!(check.get("details").and_then(|v| v.as_array()).is_some());
    }
}

mod bundle_axes;
mod consistency_registration;
mod envelope_consistency;
mod function_obligation;
mod kind_dispatch;
mod unit_contracts;

#[test]
fn base64_decoder_handles_known_vectors() {
    assert_eq!(b64_decode("aGVsbG8=").unwrap(), b"hello".to_vec());
    assert_eq!(b64_decode("").unwrap(), Vec::<u8>::new());
    assert_eq!(b64_decode("AA==").unwrap(), vec![0u8]);
    assert!(b64_decode("!!!").is_err(), "非法字符必须报错");
    assert!(b64_decode("A").is_err(), "长度不合法必须报错");
}
