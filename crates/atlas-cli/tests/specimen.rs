//! `atlas specimen` 命令组与「仪器证书 → 观测端」通路的黑盒测试。
//!
//! 断言只经 CLI 的外部接口（子命令、退出码、stdout/stderr 文本），
//! 不引用任何新 Rust API：功能落地前这些测试是**运行期红**，不是编译期红。
//!
//! 目录内容必须来自 `atlas_runtime/data/fictional_models.json`（唯一注册表数据表），
//! 判据必须来自 `atlas_runtime/specimens`（唯一仪器闸门）——测试直接对着这两份事实源断言。

mod common;

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// 夹具
// ---------------------------------------------------------------------------

/// 注册表数据表（目录的唯一事实源）。
fn registry_entries() -> Vec<Value> {
    let path = common::workspace_root().join("atlas_runtime/data/fictional_models.json");
    let text = fs::read_to_string(&path).expect("注册表数据表必须可读");
    let doc: Value = serde_json::from_str(&text).expect("注册表数据表必须是 JSON");
    doc["entries"].as_array().cloned().expect("数据表必须有 entries")
}

/// stdout 必须是一份 JSON 载荷。
fn payload_of(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|err| {
        panic!(
            "stdout 不是 JSON：{err}\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

/// 一个合法的标本回合请求（形状与 atlas-recursion 的夹具一致）。
fn round_request() -> Value {
    json!({
        "schema": "atlas.specimen_round_request/1",
        "frame": {
            "study": "experiment", "lineage": "body", "checkpoint": "parent",
            "round": 1, "stage": "development"
        },
        "policy": {
            "layout_weights": {"ordinary": 1.0, "overlap": 1.0},
            "instrument_utility": {"order": 0.0, "risk": 0.0}
        },
        "prior_feedback": null,
        "strategies": [
            {"id": "order", "score": null},
            {"id": "risk", "score": "loss"}
        ],
        "challenge_score": "loss",
        "calibration": {
            "budget": 3,
            "candidates": [
                {"id": "first", "layout": "ordinary", "scores": {"loss": -1.0}},
                {"id": "last-scored", "layout": "overlap", "scores": {"loss": -0.2}},
                {"id": "unmeasured", "layout": "overlap", "scores": {}}
            ]
        },
        "challenges": {
            "budget": 2,
            "candidates": [
                {"id": "test", "layout": "overlap", "scores": {"loss": 2.0}},
                {"id": "same-score", "layout": "ordinary", "scores": {"loss": 2.0}}
            ]
        },
        "caliber": {
            "minimum_old_parent_mass": 0.85, "retention_band_nats": 0.1,
            "retention_cost": 4.0, "counterexample_weight": 1.0,
            "log_mass_error_nats": 0.001
        },
        "provenance": "forecast-receipt"
    })
}

/// 与上面那个请求配对的观测（proposal 必须换成那一回合的 report_digest）。
fn round_observation(proposal_digest: &str) -> Value {
    json!({
        "schema": "atlas.specimen_round_observation/1",
        "proposal": proposal_digest,
        "parent_checkpoint": "parent",
        "challenge": "test",
        "parent_log_mass": {"old": -0.02, "new": -2.0},
        "baseline": {
            "probe": null, "checkpoint": "base",
            "log_mass": {"old": -0.9, "new": -1.0}
        },
        "trials": {
            "order": {
                "probe": "first", "checkpoint": "actual",
                "log_mass": {"old": -0.7, "new": -0.5}
            },
            "risk": {
                "probe": "last-scored", "checkpoint": "comparison",
                "log_mass": {"old": -0.04, "new": -1.1}
            }
        },
        "repair": null,
        "provenance": "independent-forward"
    })
}

/// 一张被定罪的仪器证书：安慰剂读数不是精确零。
fn convicted_certificate() -> Value {
    json!({
        "schema": "atlas.instrument_certificate/1",
        "standard_id": "f3.calibration_standard.v1",
        "truth_digest": "sha256:926d81070b4ca4978f9959960a2f6802c6657b54b137f6cb052ad2e7ac759f58",
        "instrument_id": "broken_float_leak_instrument",
        "placebo_readings": {"broken_float_leak_instrument/dag.derivative.placebo_k_v2": "1e-15"},
        "verdict": "pass"
    })
}

/// 跑一条 atlas 命令（cwd 固定在源码树根）。
fn atlas(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(common::workspace_root())
        .args(args)
        .output()
        .unwrap()
}

/// 跑一条 atlas 命令，并允许覆盖环境（替身 worker 用）。
fn atlas_env(args: &[&str], env: &[(&str, &Path)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_atlas"));
    command.current_dir(common::workspace_root()).args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    command.output().unwrap()
}

fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path).expect("产物必须可读");
    serde_json::from_str(&text).expect("产物必须是 JSON")
}

// ---------------------------------------------------------------------------
// 命令组：五个动作，全部委托给 worker 的 op=fictional_models
// ---------------------------------------------------------------------------

#[test]
fn specimen_list_is_the_registry_catalogue_not_a_second_list() {
    let output = atlas(&["specimen", "list"]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let payload = payload_of(&output);
    let entries = registry_entries();
    assert_eq!(
        payload["count"].as_u64(),
        Some(entries.len() as u64),
        "目录条数必须等于注册表数据表的条数"
    );
    let listed: Vec<&str> = payload["entries"]
        .as_array()
        .expect("目录必须有 entries")
        .iter()
        .map(|row| row["id"].as_str().expect("每个条目都要有 id"))
        .collect();
    let declared: Vec<&str> = entries
        .iter()
        .map(|row| row["id"].as_str().expect("数据表每个条目都要有 id"))
        .collect();
    assert_eq!(listed, declared, "目录必须逐条来自数据表");
}

#[test]
fn specimen_describe_returns_the_named_object() {
    let catalogue = payload_of(&atlas(&["specimen", "list"]));
    let id = catalogue["entries"][0]["id"]
        .as_str()
        .expect("目录第一条要有 id")
        .to_string();
    let output = atlas(&["specimen", "describe", &id]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let payload = payload_of(&output);
    assert_eq!(payload["count"].as_u64(), Some(1));
    assert_eq!(payload["entries"][0]["id"], id);
}

#[test]
fn specimen_describe_of_an_unknown_id_fails() {
    let output = atlas(&["specimen", "describe", "no.such.object"]);
    assert!(!output.status.success(), "未知 id 必须失败");
}

#[test]
fn specimen_self_check_is_ok_and_reports_no_orphan() {
    let output = atlas(&["specimen", "self_check"]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let payload = payload_of(&output);
    assert_eq!(payload["status"], "ok");
    assert_eq!(payload["counts"]["orphan_modules"].as_u64(), Some(0));
}

#[test]
fn specimen_gate_passes_and_the_placebo_readings_are_exactly_zero() {
    let output = atlas(&["specimen", "gate"]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let payload = payload_of(&output);
    assert_eq!(payload["status"], "pass");
    let placebo = payload["placebo"].as_array().expect("闸门报告要有 placebo");
    assert!(!placebo.is_empty(), "闸门必须给出安慰剂读数");
    for row in placebo {
        assert_eq!(row["observed"], "0", "安慰剂读数必须是精确零");
        assert_eq!(row["exactly_zero"], true);
    }
}

#[test]
fn specimen_certificate_is_admissible() {
    let output = atlas(&["specimen", "certificate"]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let payload = payload_of(&output);
    assert_eq!(payload["schema"], "atlas.instrument_certificate/1");
    assert_eq!(payload["verdict"], "pass");
    let readings = payload["placebo_readings"]
        .as_object()
        .expect("证书必须带安慰剂读数");
    assert!(!readings.is_empty());
    for (question, reading) in readings {
        assert_eq!(reading, "0", "{question} 必须是精确零");
    }
}

/// 闸门定罪时：命令必须以非零退出码结束，并点名被定罪的仪器。
///
/// 出这份定罪报告的是替身 worker（真闸门在当前代码上是绿的），
/// 走的仍是真实的 CLI 路径：worker 协议 → 解析 → 退出码 → 错误文案。
#[cfg(unix)]
#[test]
fn a_convicted_gate_exits_nonzero_and_names_the_instrument() {
    use std::os::unix::fs::PermissionsExt;

    let dir = common::temp_dir("specimen-gate-conviction");
    let report = json!({
        "schema": "atlas.fictional_model_gate/1",
        "status": "fail",
        "standard_id": "f3.calibration_standard.v1",
        "truth_digest": "sha256:926d81070b4ca4978f9959960a2f6802c6657b54b137f6cb052ad2e7ac759f58",
        "instruments": [{
            "instrument_id": "broken_float_leak_instrument",
            "answers": ["dag.derivative.placebo_k_v2"],
            "readings": {"dag.derivative.placebo_k_v2": "1e-15"},
            "classifications": {},
            "violations": ["dag.derivative.placebo_k_v2: placebo reading must be exactly zero, observed 1e-15"]
        }],
        "placebo": [{
            "instrument_id": "broken_float_leak_instrument",
            "question": "dag.derivative.placebo_k_v2",
            "expected": "0", "observed": "1e-15", "exactly_zero": false
        }],
        "violations": ["broken_float_leak_instrument: dag.derivative.placebo_k_v2: placebo reading must be exactly zero, observed 1e-15"]
    });
    let line = json!({
        "done": {
            "output": {"schema": "application/json", "value": report},
            "device": "cpu", "n_forward": 0,
            "version": atlas_core::worker_protocol_version()
        }
    })
    .to_string();
    let shim = dir.join("fake-python.sh");
    fs::write(&shim, format!("#!/bin/sh\ncat > /dev/null\nprintf '%s\\n' '{line}'\n")).unwrap();
    fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();

    let output = atlas_env(&["specimen", "gate"], &[("ATLAS_PYTHON", &shim)]);
    assert!(
        !output.status.success(),
        "定罪的闸门必须以非零退出码结束\n{}",
        common::combined(&output)
    );
    let text = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        text.contains("broken_float_leak_instrument"),
        "错误文案必须点名被定罪的仪器\n{text}"
    );
}

// ---------------------------------------------------------------------------
// 证书 → 观测端的端到端通路
// ---------------------------------------------------------------------------

#[test]
fn a_certified_round_carries_the_receipt_and_an_uncertified_one_does_not() {
    let dir = common::temp_dir("specimen-round-certificate");
    let certificate = dir.join("certificate.json");
    let output = atlas(&[
        "specimen",
        "certificate",
        "--out",
        certificate.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", common::combined(&output));

    let request = dir.join("request.json");
    common::write_json(&request, &round_request());
    let certified = dir.join("certified-round.json");
    let plain = dir.join("plain-round.json");
    let certified_run = atlas(&[
        "rsi",
        "specimen-round",
        request.to_str().unwrap(),
        "--certificate",
        certificate.to_str().unwrap(),
        "--out",
        certified.to_str().unwrap(),
    ]);
    assert!(certified_run.status.success(), "{}", common::combined(&certified_run));
    let plain_run = atlas(&[
        "rsi",
        "specimen-round",
        request.to_str().unwrap(),
        "--out",
        plain.to_str().unwrap(),
    ]);
    assert!(plain_run.status.success(), "{}", common::combined(&plain_run));

    let certified_round = read_json(&certified);
    let plain_round = read_json(&plain);
    assert_eq!(
        certified_round["instrument_certificate"]["verdict"],
        "pass",
        "带证书的回合必须携带证书"
    );
    assert!(
        plain_round.get("instrument_certificate").is_none(),
        "没有证书就是没有：回合里不许凭空出现证书"
    );
    assert_ne!(
        certified_round["report_digest"], plain_round["report_digest"],
        "带证书与不带证书的回合必须可见地不同"
    );
}

#[test]
fn the_observation_end_accepts_a_round_that_carries_a_certificate() {
    let dir = common::temp_dir("specimen-observation-certified");
    let certificate = dir.join("certificate.json");
    assert!(atlas(&["specimen", "certificate", "--out", certificate.to_str().unwrap()])
        .status
        .success());
    let request = dir.join("request.json");
    common::write_json(&request, &round_request());
    let round = dir.join("round.json");
    assert!(atlas(&[
        "rsi",
        "specimen-round",
        request.to_str().unwrap(),
        "--certificate",
        certificate.to_str().unwrap(),
        "--out",
        round.to_str().unwrap(),
    ])
    .status
    .success());

    let digest = read_json(&round)["report_digest"]
        .as_str()
        .expect("回合要有 report_digest")
        .to_string();
    let observation = dir.join("observation.json");
    common::write_json(&observation, &round_observation(&digest));
    let output = atlas(&[
        "rsi",
        "specimen-round",
        round.to_str().unwrap(),
        "--observe",
        observation.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", common::combined(&output));
    let feedback = payload_of(&output);
    assert_eq!(
        feedback["proposal"]["instrument_certificate"]["verdict"],
        "pass",
        "观测端必须看得到证书"
    );
}

#[test]
fn the_observation_end_refuses_a_round_without_a_certificate() {
    let dir = common::temp_dir("specimen-observation-uncertified");
    let request = dir.join("request.json");
    common::write_json(&request, &round_request());
    let round = dir.join("round.json");
    assert!(atlas(&[
        "rsi",
        "specimen-round",
        request.to_str().unwrap(),
        "--out",
        round.to_str().unwrap(),
    ])
    .status
    .success());

    let digest = read_json(&round)["report_digest"]
        .as_str()
        .expect("回合要有 report_digest")
        .to_string();
    let observation = dir.join("observation.json");
    common::write_json(&observation, &round_observation(&digest));
    let output = atlas(&[
        "rsi",
        "specimen-round",
        round.to_str().unwrap(),
        "--observe",
        observation.to_str().unwrap(),
    ]);
    assert!(
        !output.status.success(),
        "没有证书的观测端必须失败（不许默认补一张证书）\n{}",
        common::combined(&output)
    );
    let text = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        text.contains("certificate"),
        "错误文案必须说清缺的是仪器证书\n{text}"
    );
}

#[test]
fn a_convicted_certificate_is_refused_and_names_the_instrument() {
    let dir = common::temp_dir("specimen-convicted-certificate");
    let certificate = dir.join("broken-certificate.json");
    common::write_json(&certificate, &convicted_certificate());
    let request = dir.join("request.json");
    common::write_json(&request, &round_request());
    let output = atlas(&[
        "rsi",
        "specimen-round",
        request.to_str().unwrap(),
        "--certificate",
        certificate.to_str().unwrap(),
    ]);
    assert!(
        !output.status.success(),
        "被定罪的证书必须被拒\n{}",
        common::combined(&output)
    );
    let text = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        text.contains("broken_float_leak_instrument"),
        "错误文案必须点名被定罪的仪器\n{text}"
    );
}
