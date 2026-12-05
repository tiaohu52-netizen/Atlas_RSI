//! CLI 集成测试共用的合成夹具。
//!
//! 每个 `tests/*.rs` 是独立 binary，`common` 会被分别编译一次；用不到的项在该
//! binary 里就是 dead code，所以整体放行，而不是把夹具复制三份。

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

/// 进程内序号：同一纳秒里两次调用也不会撞名。
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-{tag}-{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("系统时间早于 UNIX_EPOCH")
            .as_nanos(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

pub fn atlas(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(args)
        .output()
        .unwrap()
}

pub fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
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

fn direction(space: &str, label: &str, kind: &str) -> Value {
    json!({
        "id": format!("{space}.{label}"),
        "space": space,
        "kind": kind,
        "definition": "synthetic g/||g||",
        "definition_split": "calibration",
        "frame": format!("{space}.frame"),
        "digest": "d",
        "seed": 7
    })
}

/// 合成响应批次：`parameter` 响应正好是 `activation` 的两倍，null 方向每 split 只有一个点。
///
/// 解析真值已知，因此对照报告的结论可以被断言，而不是「跑出来了就算对」。
pub fn response_batch() -> Value {
    let mut measurements = Vec::new();
    for split in ["calibration", "evaluation"] {
        for (alpha, activation) in [(0.01, 1.0), (0.1, 10.0)] {
            for (space, delta) in [("parameter", activation * 2.0), ("activation", activation)] {
                measurements.push(measurement(
                    &format!("m.{space}.task.{split}.{alpha}"),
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
            measurements.push(measurement(
                &format!("m.{space}.null.{split}"),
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
            {"id": "parameter", "kind": "parameter", "target": "w", "frame": "parameter.frame"},
            {"id": "activation", "kind": "activation", "target": "h", "frame": "activation.frame"}
        ],
        "directions": [
            direction("parameter", "task", "task"),
            direction("activation", "task", "task"),
            direction("parameter", "null", "null"),
            direction("activation", "null", "null")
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
