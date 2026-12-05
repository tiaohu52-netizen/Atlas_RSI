//! worker 回执的诚实状态：没测到读数就不许说「完成」。
//!
//! 用一个假 worker（只回一行收据，不碰真实运行时）驱动真实的 CLI 路径：
//! 回执 → 步骤状态 → 任务状态 → 退出码 → show 展示。

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

/// 假 worker：读掉请求（免得 broken pipe），再吐一行收据。
#[cfg(unix)]
fn fake_worker(dir: &Path, receipt: &str) -> PathBuf {
    let path = dir.join("fake-worker.sh");
    fs::write(
        &path,
        format!("#!/bin/sh\ncat > /dev/null\nprintf '%s\\n' '{}'\n", receipt),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[cfg(windows)]
fn fake_worker(dir: &Path, receipt: &str) -> PathBuf {
    let path = dir.join("fake-worker.cmd");
    fs::write(
        &path,
        format!("@echo off\r\ntype nul\r\necho {}\r\n", receipt),
    )
    .unwrap();
    path
}

fn agent(root: &Path, python: &Path, args: &[&str]) -> Output {
    let mut full = vec!["agent", "--root", root.to_str().unwrap(), "--json"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(common::workspace_root())
        .env("ATLAS_PYTHON", python)
        .args(&full)
        .output()
        .unwrap()
}

fn task_with_worker_step(dir: &Path, id: &str) -> PathBuf {
    let path = dir.join("task.json");
    let workspace = dir.to_str().unwrap().to_string();
    let store = dir.join("store").to_str().unwrap().to_string();
    common::write_json(
        &path,
        &json!({
            "schema": "atlas.agent_task_request/1",
            "id": id,
            "goal": "measure one reading and report it honestly",
            "budget": 1,
            "workspace": workspace,
            "store": store,
            "steps": [{
                "id": "probe",
                "kind": "worker",
                "request": {"op": "command"}
            }]
        }),
    );
    path
}

/// 一行 done 收据（线格式版本从协议数据文件取，不在测试里抄常量）。
fn receipt_line(fields: &[(&str, Value)]) -> String {
    let mut done = serde_json::Map::new();
    done.insert(
        "version".into(),
        json!(atlas_core::worker_protocol_version()),
    );
    for (key, value) in fields {
        done.insert((*key).to_string(), value.clone());
    }
    json!({"done": Value::Object(done)}).to_string()
}

#[test]
fn needs_backend_receipt_is_not_reported_as_ready() {
    let dir = common::temp_dir("agent-worker-needs-backend");
    let root = dir.join("root");
    fs::create_dir_all(&root).unwrap();
    let python = fake_worker(
        &dir,
        &receipt_line(&[
            ("status", json!("needs_backend")),
            ("n_forward", json!(0)),
        ]),
    );
    let id = "worker-needs-backend";
    let task = task_with_worker_step(&dir, id);
    let created = agent(&root, &python, &["create", task.to_str().unwrap()]);
    assert!(created.status.success(), "{}", common::combined(&created));

    let run = agent(&root, &python, &["run", id]);
    assert!(
        !run.status.success(),
        "未裁定不许退出 0：{}",
        common::combined(&run)
    );

    let shown = agent(&root, &python, &["show", id]);
    assert!(shown.status.success(), "{}", common::combined(&shown));
    let state: Value = serde_json::from_slice(&shown.stdout).unwrap();
    assert_eq!(state["status"], "needs_attention", "{state}");
    assert_eq!(
        state["steps"][0]["attempts"][0]["status"],
        "needs_component",
        "{state}"
    );
    assert_eq!(
        state["steps"][0]["attempts"][0]["worker_status"],
        "needs_backend",
        "{state}"
    );
}

#[test]
fn legacy_receipt_without_status_keeps_the_old_behavior() {
    let dir = common::temp_dir("agent-worker-legacy-receipt");
    let root = dir.join("root");
    fs::create_dir_all(&root).unwrap();
    let python = fake_worker(&dir, &receipt_line(&[("n_rows", json!(32))]));
    let id = "worker-legacy-receipt";
    let task = task_with_worker_step(&dir, id);
    let created = agent(&root, &python, &["create", task.to_str().unwrap()]);
    assert!(created.status.success(), "{}", common::combined(&created));

    let run = agent(&root, &python, &["run", id]);
    assert!(
        run.status.success(),
        "老回执的行为不许变：{}",
        common::combined(&run)
    );
    let state: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(state["status"], "completed", "{state}");
    assert_eq!(state["steps"][0]["attempts"][0]["status"], "ready", "{state}");
}

#[test]
fn ready_receipt_with_reading_stays_ready() {
    let dir = common::temp_dir("agent-worker-ready-receipt");
    let root = dir.join("root");
    fs::create_dir_all(&root).unwrap();
    let python = fake_worker(
        &dir,
        &receipt_line(&[
            ("status", json!("ready")),
            ("n_forward", json!(3)),
            (
                "output",
                json!({"schema": "atlas.value.json/1", "value": {"reading": 1.0}}),
            ),
        ]),
    );
    let id = "worker-ready-receipt";
    let task = task_with_worker_step(&dir, id);
    let created = agent(&root, &python, &["create", task.to_str().unwrap()]);
    assert!(created.status.success(), "{}", common::combined(&created));

    let run = agent(&root, &python, &["run", id]);
    assert!(
        run.status.success(),
        "真测到读数不许失败：{}",
        common::combined(&run)
    );
    let state: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(state["status"], "completed", "{state}");
    assert_eq!(state["steps"][0]["attempts"][0]["status"], "ready", "{state}");
}
