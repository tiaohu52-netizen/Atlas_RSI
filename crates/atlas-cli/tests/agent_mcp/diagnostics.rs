//! 诊断面：非法调用指名道姓、doctor 与 CLI 一致、focus 同路、legacy 记录被标记。

use super::*;

#[test]
fn illegal_calls_name_the_field_and_hand_back_a_legal_example() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-illegal"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let mut client = Client::start(&binary, &workspace);

    // A missing field is named, with the required list, an example and the contract.
    let message = client.tool_error("atlas_task", json!({"action": "run"}));
    assert!(message.contains("缺少必填字段"), "{message}");
    assert!(message.contains("必填字段"), "{message}");
    assert!(message.contains("最小合法样例"), "{message}");
    assert!(message.contains("atlas_schema"), "{message}");

    // An unknown action lists the actions that do exist.
    let message = client.tool_error("atlas_task", json!({"action": "nope"}));
    assert!(message.contains("可用 action"), "{message}");
    assert!(message.contains("create"), "{message}");

    // An unknown field is named instead of being ignored.
    let message = client.tool_error(
        "atlas_task",
        json!({
            "action": "create",
            "request": {
                "schema": "atlas.agent_task_request/1",
                "id": "t",
                "goal": "g",
                "budget": 1
            },
            "extra": 1
        }),
    );
    assert!(message.contains("extra"), "{message}");

    // The nested envelope form is accepted as well.
    let listed = client.tool("atlas_task", json!({"action": "list", "arguments": {}}));
    assert!(listed["tasks"].is_array(), "{listed}");
    client.finish();
}

#[test]
fn the_mcp_doctor_agrees_with_capability_doctor() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-doctor"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);

    let cli = native(&binary, &workspace)
        .args(["capability", "doctor", "--json"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&cli.stdout).to_string();
    let capability: Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("capability doctor did not answer: {text} ({error})"));
    let shared = capability["checks"].as_array().unwrap().clone();
    assert!(!shared.is_empty(), "{capability}");

    let mut client = Client::start(&binary, &workspace);
    let doctor = client.tool("atlas_doctor", json!({}));
    let checks = doctor["checks"].as_array().unwrap();
    for check in &shared {
        let name = check["name"].as_str().unwrap();
        let same = checks
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap_or_else(|| panic!("{name} is missing from the MCP doctor: {doctor}"));
        assert_eq!(same["status"], check["status"], "{name}: {doctor}");
    }
    // The MCP doctor keeps its worker-side checks on top of the shared ones.
    for name in [
        "worker",
        "python",
        "backends",
        "worker_operations",
        "task_root",
    ] {
        assert!(
            checks.iter().any(|check| check["name"] == name),
            "{name} missing: {doctor}"
        );
    }
    client.finish();
}

#[test]
fn focus_uses_the_same_path_as_the_cli() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-focus"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);

    let cli = native(&binary, &workspace)
        .args(["agent", "focus", "--json"])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{}", common::combined(&cli));
    let cli_focus: Value = serde_json::from_slice(&cli.stdout).unwrap();
    let cli_path = cli_focus["path"].as_str().unwrap().to_string();

    // The server is started with its own task root: the research context still
    // lives where the command puts it.
    let custom = workspace.join("custom-root");
    fs::create_dir_all(&custom).unwrap();
    let mut client = Client::start_with(
        &binary,
        &workspace,
        &["agent", "serve", "--root", custom.to_str().unwrap()],
    );
    let focus = client.tool("atlas_focus", json!({}));
    assert_eq!(focus["path"].as_str().unwrap(), cli_path);
    client.finish();
}

#[test]
fn legacy_worker_records_are_marked_unverified() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-legacy"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let id = "legacy-worker-record";
    let request = json!({
        "schema": "atlas.agent_task_request/1",
        "id": id,
        "goal": "measure one reading",
        "budget": 1,
        "steps": [{"id": "probe", "kind": "worker", "request": {"op": "command"}}]
    });
    let request_path = workspace.join("legacy.json");
    common::write_json(&request_path, &request);
    let created = native(&binary, &workspace)
        .args(["agent", "create", request_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(created.status.success(), "{}", common::combined(&created));

    // The attempt is written the way a record from before the closing-status
    // vocabulary looks: ready, but the receipt carries no done.status.
    let tasks_root = workspace.join("work").join("agent").join("tasks");
    let mut found = None;
    for entry in fs::read_dir(&tasks_root).unwrap() {
        let candidate = entry.unwrap().path().join("task.json");
        if !candidate.is_file() {
            continue;
        }
        let value: Value = serde_json::from_slice(&fs::read(&candidate).unwrap()).unwrap();
        if value["id"] == id {
            found = Some((candidate, value));
        }
    }
    let (record_path, mut record) = found.expect("the created task record");
    record["steps"][0]["attempts"] = json!([{
        "number": 1,
        "request": request["steps"][0],
        "started_ms": 0,
        "ended_ms": 1,
        "elapsed_ms": 1,
        "status": "ready",
        "artifact": "artifact.json",
        "stderr": null,
        "result_schema": null,
        "issues": [],
        "error": null,
        "has_output": true
    }]);
    common::write_json(&record_path, &record);

    let mut client = Client::start(&binary, &workspace);
    let listed = client.tool("atlas_task", json!({"action": "list"}));
    let tasks = listed["tasks"].as_array().unwrap();
    let summary = tasks
        .iter()
        .find(|task| task["id"] == id)
        .expect("the legacy task in the MCP list");
    assert_eq!(summary["legacy_unverified"], true, "{summary}");
    assert_eq!(
        summary["legacy_unverified_steps"],
        json!(["probe"]),
        "{summary}"
    );
    assert!(
        summary["legacy_unverified_note"]
            .as_str()
            .unwrap()
            .contains("收尾状态词表"),
        "{summary}"
    );

    let shown = client.tool("atlas_task", json!({"action": "show", "id": id}));
    assert_eq!(shown["legacy_unverified"], true, "{shown}");
    // The judgement itself does not change: the record is marked, not re-judged.
    assert_eq!(
        shown["steps"][0]["attempts"][0]["status"],
        "ready",
        "{shown}"
    );
    client.finish();

    // The CLI shows the same marker.
    let cli = native(&binary, &workspace)
        .args(["agent", "list", "--json"])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{}", common::combined(&cli));
    let listed: Value = serde_json::from_slice(&cli.stdout).unwrap();
    let entry = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|task| task["id"] == id)
        .expect("the legacy task in the CLI list");
    assert_eq!(entry["legacy_unverified"], true, "{entry}");
}

/// Start the MCP server on the same isolated fixture, with worker and backend
/// overrides placed on top of the cleaned environment.
fn doctor_client(binary: &Path, workspace: &Path, overrides: &[(&str, &Path)]) -> Client {
    let mut command = native(binary, workspace);
    for (key, value) in overrides {
        command.env(key, value);
    }
    let mut process = command
        .args(["agent", "serve"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let input = process.stdin.take().unwrap();
    let output = BufReader::new(process.stdout.take().unwrap());
    Client {
        process,
        input,
        output,
        id: 0,
    }
}

/// A worker that consumes the discovery request and answers one done receipt.
fn receipt_worker(dir: &Path, receipt: &Value) -> PathBuf {
    let line = receipt.to_string();
    #[cfg(unix)]
    let path = {
        let path = dir.join("receipt-worker.sh");
        fs::write(
            &path,
            format!("#!/bin/sh\ncat > /dev/null\nprintf '%s\\n' '{line}'\n"),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    };
    #[cfg(windows)]
    let path = {
        let path = dir.join("receipt-worker.cmd");
        fs::write(&path, format!("@echo off\r\ntype nul\r\necho {line}\r\n")).unwrap();
        path
    };
    path
}

fn named_check<'a>(doctor: &'a Value, name: &str) -> &'a Value {
    doctor["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == name)
        .unwrap_or_else(|| panic!("{name} missing from the MCP doctor: {doctor}"))
}

#[test]
fn the_mcp_doctor_labels_each_failure_path_it_can_reach() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-doctor-labels"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let absent_worker = workspace.join("absent-worker.py");

    // 1. The worker cannot be resolved: the check stays "missing" and keeps the error text.
    let mut client = doctor_client(
        &binary,
        &workspace,
        &[("ATLAS_WORKER", absent_worker.as_path())],
    );
    let doctor = client.tool("atlas_doctor", json!({}));
    let worker = named_check(&doctor, "worker");
    assert_eq!(worker["status"], "missing", "{doctor}");
    let error = worker["error"].as_str().unwrap_or_default();
    assert!(error.contains("ATLAS_WORKER"), "{doctor}");
    assert_eq!(
        named_check(&doctor, "worker_operations")["status"],
        "needs_backend",
        "{doctor}"
    );
    assert_eq!(doctor["status"], "degraded", "{doctor}");
    client.finish();

    // 2. The backend directory cannot be read: "needs_backend" keeps the reason.
    let absent_backends = workspace.join("absent-backends");
    let mut client = doctor_client(
        &binary,
        &workspace,
        &[
            ("ATLAS_WORKER", absent_worker.as_path()),
            ("ATLAS_BACKENDS", absent_backends.as_path()),
        ],
    );
    let doctor = client.tool("atlas_doctor", json!({}));
    let backends = named_check(&doctor, "backends");
    assert_eq!(backends["status"], "needs_backend", "{doctor}");
    assert!(
        backends["detail"]
            .as_str()
            .unwrap_or_default()
            .contains("absent-backends"),
        "{doctor}"
    );
    assert_eq!(doctor["status"], "degraded", "{doctor}");
    client.finish();

    // 3. The worker declares operations but no operation_index: "observed", not "ok".
    let receipt = json!({"done": {
        "version": atlas_core::worker_protocol_version(),
        "operations": ["live", "analyze"],
    }});
    let fake = receipt_worker(&workspace, &receipt);
    let script = common::workspace_root().join("python").join("atlas_worker.py");
    let mut client = doctor_client(
        &binary,
        &workspace,
        &[
            ("ATLAS_WORKER", script.as_path()),
            ("ATLAS_PYTHON", fake.as_path()),
        ],
    );
    let doctor = client.tool("atlas_doctor", json!({}));
    let operations = named_check(&doctor, "worker_operations");
    assert_eq!(operations["status"], "observed", "{doctor}");
    assert_eq!(operations["operation_count"], json!(2), "{doctor}");
    // 这条路径的 worker 只回执了操作清单、没有 operation_index：
    // 标本操作无从计数，给 null 而不是把「没看见」折成 0。
    assert_eq!(operations["specimen_operation_count"], json!(null), "{doctor}");
    assert_eq!(named_check(&doctor, "worker")["status"], "ok", "{doctor}");
    client.finish();
}
