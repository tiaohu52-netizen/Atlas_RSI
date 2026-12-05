//! 见证链：声明的观测来源为上下文作证。

use super::*;

/// 见证链条全环（R9 清偿「生产者缺失」）：声明观测源 → 对照自动定位上游 →
/// 重算摘要核对通过 → 读数口径落到 witness 档。上游摘要由 declare-source 与
/// contrast 各自独立重算，声明的 digest 抄不来。
#[test]
fn declared_observation_source_attests_the_context_as_witness() {
    let dir = temp_dir("witness");
    let artifact = dir.join("response.artifact.json");
    fs::write(
        &artifact,
        serde_json::to_string_pretty(&response_batch()).unwrap(),
    )
    .unwrap();

    // 上游测量产物：atlas.bundle/2，caliber.extra 记录逐行样本与口径键。
    let bundle = dir.join("upstream.bundle.json");
    write_json(
        &bundle,
        &json!({
            "schema": "atlas.bundle/2",
            "key": "response.observation.demo",
            "kind": "vector",
            "unit": "nll",
            "axes": {},
            "caliber": {
                "estimator": "worker.measure",
                "rowset": "per_text",
                "n": 2,
                "aggregation": "mean",
                "scope": "n/a",
                "extra": {
                    "samples": [{"index": 0}, {"index": 1}],
                    "eval_pos": [3, 7],
                    "invocation": 1,
                    "phase": "decode",
                    "cache_position": 5,
                    "source_dtype": "f64",
                    "device": "cpu"
                }
            },
            "provenance": {
                "artifact": "upstream.bundle.json",
                "script": "test-fixture",
                "model_hash": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "snapshot_id": "witness-fixture",
                "created": "2026-11-16T00:00:00Z",
                "created_at": "2026-11-16T00:00:00Z",
                "argv": ["fixture"],
                "forward_count": 1,
                "events_digest": "sha256:events",
                "directions_digest": "sha256:directions",
                "parameter_restored": true
            },
            "value": {
                "dtype": "f64",
                "shape": [2],
                "data_base64": "AAAAAAAA8D8AAAAAAEQ="
            }
        }),
    );

    // 声明半环：重算上游摘要并写进批次 meta.observation_source。
    let declare = atlas(&[
        "response",
        "declare-source",
        artifact.to_str().unwrap(),
        "--upstream",
        bundle.to_str().unwrap(),
    ]);
    assert!(declare.status.success(), "{}", combined(&declare));
    let stamped: Value =
        serde_json::from_str(&fs::read_to_string(&artifact).unwrap()).unwrap();
    let pointer = &stamped["meta"]["observation_source"];
    assert_eq!(pointer["artifact"], bundle.to_str().unwrap());
    assert!(pointer["digest"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));
    assert_eq!(pointer["schema"], "atlas.bundle/2");

    // 判定半环：contrast 不给 --upstream，按声明自动定位并核对 ⇒ witness 档口径。
    let report = dir.join("response.contrast.json");
    let run = atlas(&[
        "response",
        "contrast",
        artifact.to_str().unwrap(),
        "--space-a",
        "parameter",
        "--space-b",
        "activation",
        "--tolerance",
        "0.05",
        "--reference-kind",
        "null",
        "--readout-quantity",
        "parameter_to_activation_amplitude_scale",
        "--out",
        report.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let value: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    let readouts = value["readouts"].as_array().expect("readouts 已发布");
    assert!(
        !readouts.is_empty(),
        "witness 档下也应发布读数（数量来自批次尺度）"
    );
    for readout in readouts {
        // witness 只落在报告顶层的 observation 块；readout 层带的是口径键 + 出处。
        assert_eq!(readout["context_origin"], "witness", "{readout}");
    }
    let witness = &value["observation"]["witness"];
    assert_eq!(witness["schema"], "atlas.bundle/2", "{value}");
    assert_eq!(witness["artifact"], bundle.to_str().unwrap(), "{witness}");
    assert!(witness["digest"].as_str().unwrap().starts_with("sha256:"));
}
