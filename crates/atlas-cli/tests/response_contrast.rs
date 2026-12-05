//! 对照面的集成测试：合成夹具留在本文件，被测职责分到同目录下的子模块。
//!
//! 合成响应批次与对照报告工具是所有场景共用的，因此留在根；
//! 每个场景文件只写它自己那一条被测职责。

mod common;

#[path = "response_contrast/caliber.rs"]
mod caliber;
#[path = "response_contrast/report.rs"]
mod report;
#[path = "response_contrast/witness.rs"]
mod witness;

use common::{atlas, combined, write_json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-response-contrast-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn measurement(
    id: &str,
    space: &str,
    direction: &str,
    split: &str,
    alpha: f64,
    sign: i8,
    delta: f64,
) -> Value {
    json!({
        "id": id,
        "baseline": format!("b.{split}"),
        "split": split,
        "space": space,
        "direction": direction,
        "alpha": alpha,
        "sign": sign,
        "status": "ready",
        "nll": 1.0 + delta,
        "baseline_nll": 1.0,
        "kl_base_to_intervention": delta.abs() / 10.0,
        "kl_intervention_to_base": delta.abs() / 11.0,
        "delta_logprob_l2": delta.abs(),
        "per_text": [
            {"index": 0, "nll": 0.9 + delta * 0.6, "baseline_nll": 0.9,
             "kl_base_to_intervention": delta * 0.06, "kl_intervention_to_base": delta * 0.05,
             "delta_logprob_l2": delta * 0.6},
            {"index": 1, "nll": 1.1 + delta * 0.4, "baseline_nll": 1.1,
             "kl_base_to_intervention": delta * 0.04, "kl_intervention_to_base": delta * 0.045,
             "delta_logprob_l2": delta * 0.4}
        ]
    })
}

/// 每行的重复基线证据；ready 基线必须给满 repeat。
fn baseline(split: &str) -> Value {
    json!({
        "id": format!("b.{split}"),
        "split": split,
        "corpus": {
            "source": "fixture", "digest": "cd", "rows": 2, "token_ids_digest": "td",
            "positions": [3, 7], "target_token_ids": [11, 12]
        },
        "status": "ready",
        "nll": 1.0,
        "repeat": {
            "nll": 1.001, "nll_abs_noise": 0.001,
            "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012,
            "per_text": [
                {"index": 0, "nll": 0.9, "repeat_nll": 0.901, "nll_abs_noise": 0.001,
                 "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012},
                {"index": 1, "nll": 1.1, "repeat_nll": 1.101, "nll_abs_noise": 0.001,
                 "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012}
            ]
        }
    })
}

/// 参数空间响应是激活空间的两倍；null 方向每个 split 只有一个点。
fn response_batch() -> Value {
    let mut measurements = Vec::new();
    for split in ["calibration", "evaluation"] {
        for (alpha, task) in [(0.01, 1.0), (0.1, 10.0)] {
            for (space, delta) in [("parameter", task), ("activation", task / 2.0)] {
                let label = if space == "parameter" { "P" } else { "A" };
                measurements.push(measurement(
                    &format!("m.{label}.task.{split}.{alpha}"),
                    space,
                    &format!("{space}.task"),
                    split,
                    alpha,
                    1,
                    delta,
                ));
            }
        }
        let null_alpha = if split == "calibration" { 0.01 } else { 0.1 };
        for (space, delta) in [("parameter", 0.5), ("activation", 0.55)] {
            let label = if space == "parameter" { "P" } else { "A" };
            measurements.push(measurement(
                &format!("m.{label}.null.{split}"),
                space,
                &format!("{space}.null"),
                split,
                null_alpha,
                1,
                delta,
            ));
        }
    }
    json!({
        "schema": "atlas.response/1",
        "id": "response.cli-fixture",
        "model": {"architecture": "synthetic", "revision": "r0", "source": "s", "digest": "d"},
        "task": {
            "objective": "nll", "anchor": "last", "reduction": "mean",
            "output_probe": "logits", "metrics": ["nll"], "unit": "nat"
        },
        "condition": {
            "dtype": "f64", "device": "cpu", "seed": 7, "log_prob_dtype": "f64",
            "repeat_noise_scope": "none", "negative_kl_policy": "keep"
        },
        "spaces": [
            {"id": "parameter", "kind": "parameter", "target": "w", "frame": "w.native"},
            {"id": "activation", "kind": "activation", "target": "h", "frame": "h.native"}
        ],
        "directions": [
            {"id": "parameter.task", "space": "parameter", "kind": "task", "definition": "g/||g||",
             "definition_split": "calibration", "frame": "w.native", "digest": "d1", "seed": 7},
            {"id": "activation.task", "space": "activation", "kind": "task", "definition": "g/||g||",
             "definition_split": "calibration", "frame": "h.native", "digest": "d2", "seed": 7},
            {"id": "parameter.null", "space": "parameter", "kind": "null", "definition": "n",
             "definition_split": "calibration", "frame": "w.native", "digest": "d3", "seed": 7},
            {"id": "activation.null", "space": "activation", "kind": "null", "definition": "n",
             "definition_split": "calibration", "frame": "h.native", "digest": "d4", "seed": 7}
        ],
        "baselines": [baseline("calibration"), baseline("evaluation")],
        "measurements": measurements,
        "provenance": {
            "script": "fixture", "created_at": "2026-10-24T00:00:00Z",
            "argv": ["fixture"], "forward_count": 12,
            "events_digest": "sha256:events", "directions_digest": "sha256:directions",
            "parameter_restored": true
        }
    })
}

/// 同一份合成批次，换一个观测口径块。
fn batch_with_observation(observation: Value) -> Value {
    let mut batch = response_batch();
    batch["observation"] = observation;
    batch
}

/// 把批次写成文件并跑一次对照，返回（报告路径，报告内容）。
fn contrast_with(dir: &Path, name: &str, batch: &Value) -> (PathBuf, Value) {
    let artifact = dir.join(format!("{name}.batch.json"));
    write_json(&artifact, batch);
    let report = dir.join(format!("{name}.contrast.json"));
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
    (report, value)
}

/// 一份读数身份里的全局引用；跨产物比较时两侧必须成对给出同样的见证。
fn identity_witness(report: &Value, readout: &str) -> String {
    let found = report["readouts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == readout)
        .expect("readout");
    json!({
        "corpus": found["identity"]["corpus"].as_str().unwrap(),
        "condition": found["identity"]["condition"].as_str().unwrap(),
        "task": found["identity"]["task"].as_str().unwrap(),
        "variable": found["identity"]["variable"].as_str().unwrap(),
        "model": found["identity"]["model"].as_str().unwrap(),
    })
    .to_string()
}
