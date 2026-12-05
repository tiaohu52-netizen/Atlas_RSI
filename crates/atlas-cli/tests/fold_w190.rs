//! W190 折叠闸：缺失 / 读不出来 / 解析失败不得折成 ok / ready / observed。
//!
//! 每条断言都跑真实的 atlas 二进制。伪 Worker 是一个只读桩：它按
//! W190_STUB 里的 JSON 回应 ping 与调用，用来把「声明或输出不合约」
//! 这一侧喂给 CLI；桩脚本写在测试自己的临时目录里，不进发布树。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

fn atlas_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_atlas"))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "atlas-w190-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = std::fs::File::create(&path).expect("create file");
    file.write_all(text.as_bytes()).expect("write file");
    path
}

const STUB: &str = r#"
import json, os, sys

config = json.loads(os.environ["W190_STUB"])

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    request = json.loads(line)
    version = request.get("version")
    if request.get("inventory"):
        done = dict(config["inventory"])
    else:
        done = dict(config.get("output", {"status": "ready"}))
    if version:
        done["version"] = version
    print(json.dumps({"done": done}))
    sys.stdout.flush()
"#;

/// A CLI run whose Worker is the stub above and whose work root is the test's
/// own temporary directory.
fn run_with_stub(dir: &Path, config: &str, args: &[&str]) -> Output {
    let stub = write_file(dir, "stub_worker.py", STUB);
    let work = dir.join("work");
    std::fs::create_dir_all(&work).expect("create work root");
    let atlas = Command::new(atlas_bin())
        .current_dir(workspace_root())
        .args(args)
        .env("W190_STUB", config)
        .env("ATLAS_WORKER", &stub)
        .env("ATLAS_WORK", &work)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("run atlas");
    let _ = std::fs::remove_file(&stub);
    atlas
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(atlas_bin())
        .current_dir(workspace_root())
        .args(args)
        .env("ATLAS_WORK", dir.join("work"))
        .output()
        .expect("run atlas")
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn json(out: &Output) -> serde_json::Value {
    serde_json::from_slice(&out.stdout).expect("stdout JSON")
}

fn json_file(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).expect("read JSON file")).expect("file JSON")
}

fn stub_config(inventory: serde_json::Value, output: serde_json::Value) -> String {
    serde_json::json!({"inventory": inventory, "output": output}).to_string()
}

fn worker_row(id: &str, operation: &str, output_schema: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "status": "ready",
        "readout": false,
        "reset": false,
        "synthetic": false,
        "extensions": {
            "worker": {
                "operation": operation,
                "module": "w190_stub",
                "ports": {"output": output_schema},
                "effect": "read"
            }
        }
    })
}

/// 1. 未声明条目状态不是 ok：缺 --status 时条目记作 undetermined，并写明原因。
#[test]
fn session_append_without_status_is_not_ok() {
    let dir = temp_dir("session-append-status");
    let session = dir.join("session.json");
    let appended = dir.join("session2.json");
    let open = run(
        &dir,
        &[
            "session",
            "open",
            "--id",
            "s1",
            "--created-at",
            "2026-12-05T00:00:00Z",
            "--bindings",
            "main=synth:dense@r0#sha256:abc",
            "--out",
            session.to_str().expect("utf-8"),
        ],
    );
    assert!(open.status.success(), "{}", text(&open));
    let open_record = json_file(&session);
    assert_eq!(open_record["schema"], "atlas.session/1");

    let append = run(
        &dir,
        &[
            "session",
            "append",
            session.to_str().expect("utf-8"),
            "--question",
            "NLL on window A?",
            "--operation",
            "readout.nll",
            "--result-ref",
            "sha256:deadbeef",
            "--out",
            appended.to_str().expect("utf-8"),
        ],
    );
    assert!(append.status.success(), "{}", text(&append));
    let record = json_file(&appended);
    assert_ne!(
        record["entries"][0]["status"], "ok",
        "未声明 --status 不得记成 ok：{record}"
    );
    assert_eq!(record["entries"][0]["status"], "undetermined", "{record}");
    let unresolved = record["entries"][0]["unresolved"]
        .as_array()
        .expect("unresolved 必须是数组");
    assert!(
        unresolved
            .iter()
            .any(|item| item.as_str().unwrap_or("").contains("status")),
        "未判定必须写明原因：{record}"
    );

    let show = run(
        &dir,
        &["session", "show", appended.to_str().expect("utf-8"), "--json"],
    );
    assert!(show.status.success(), "{}", text(&show));
    let report = json(&show);
    assert_ne!(report["status"], "ok", "会话报告不得声称 ok：{report}");
}

/// 2. 未声明 availability 不是 ready。
#[test]
fn session_view_without_availability_is_not_ready() {
    let dir = temp_dir("session-view-availability");
    let view = dir.join("view.json");
    let out = run(
        &dir,
        &[
            "session",
            "view",
            "--id",
            "v1",
            "--model",
            "synth:dense",
            "--revision",
            "r0",
            "--producer",
            "readout.nll",
            "--out",
            view.to_str().expect("utf-8"),
        ],
    );
    assert!(out.status.success(), "{}", text(&out));
    let record = json_file(&view);
    assert_ne!(
        record["availability"], "ready",
        "未声明 --availability 不得标成 ready：{record}"
    );
}

/// 3. mode_index 里解析失败的行必须报出来，不能当作「没有这一行」。
#[test]
fn compose_reports_an_invalid_mode_index_row() {
    let dir = temp_dir("compose-mode-index");
    let config = stub_config(
        serde_json::json!({
            "operations": ["catalog_probe"],
            "operation_index": [worker_row("worker.catalog_probe", "catalog_probe", "atlas.value.json/1")],
            "mode_index": [{"id": "worker_mode:probe/bad", "status": "ready", "extensions": {}}]
        }),
        serde_json::json!({"status": "ready", "output": {"schema": "atlas.value.json/1", "value": {"probe": true}}}),
    );
    let composition = write_file(
        &dir,
        "composition.json",
        &serde_json::json!({
            "schema": "atlas.assembly.composition/1",
            "id": "w190.mode_index",
            "inputs": {},
            "steps": [{"id": "s1", "operation": "worker.catalog_probe", "inputs": {}}],
            "outputs": ["s1"]
        })
        .to_string(),
    );
    let out = run_with_stub(
        &dir,
        &config,
        &["component", "compose", composition.to_str().expect("utf-8")],
    );
    let body = text(&out);
    assert!(
        !out.status.success(),
        "mode_index 有解析失败的行时不能成功登记：{body}"
    );
    assert!(body.contains("mode_index"), "缺少具名原因：{body}");
    assert!(
        body.contains("worker_mode:probe/bad"),
        "原因必须点名那一行：{body}"
    );
}

/// 4. plan_crystal 解析失败必须报错，不能变成「没有可提升组合」。
#[test]
fn stream_auto_promote_reports_an_unparseable_plan_crystal() {
    let dir = temp_dir("stream-plan-crystal");
    let config = stub_config(
        serde_json::json!({
            "operations": ["crystal_probe"],
            "operation_index": [worker_row("worker.crystal_probe", "crystal_probe", "atlas.plan_crystal/1")],
            "mode_index": []
        }),
        serde_json::json!({"status": "ready", "output": {"schema": "atlas.plan_crystal/1", "value": {"threshold": "bad"}}}),
    );
    let stub = write_file(&dir, "stub_worker.py", STUB);
    let work = dir.join("work");
    std::fs::create_dir_all(&work).expect("create work root");
    let mut child = Command::new(atlas_bin())
        .current_dir(workspace_root())
        .args(["component", "invoke", "--stream", "--auto-promote"])
        .env("W190_STUB", &config)
        .env("ATLAS_WORKER", &stub)
        .env("ATLAS_WORK", &work)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn atlas component invoke --stream --auto-promote");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        let request = serde_json::json!({"operation": "worker.crystal_probe", "inputs": {}});
        writeln!(stdin, "{}", request).expect("write request");
    }
    let out = child.wait_with_output().expect("wait stream");
    let body = text(&out);
    assert!(
        !out.status.success(),
        "plan_crystal 解析失败时必须报错：{body}"
    );
    assert!(body.contains("plan_crystal"), "缺少具名原因：{body}");
    let _ = std::fs::remove_file(&stub);
}

/// 6. operation_index 解析失败时不能声称 observed。
#[test]
fn coverage_reports_an_unparseable_operation_index() {
    let dir = temp_dir("coverage-operation-index");
    let config = stub_config(
        serde_json::json!({
            "operations": ["catalog_probe"],
            "operation_index": [{"id": "worker.catalog_probe", "status": "ready", "extensions": {}}],
            "mode_index": []
        }),
        serde_json::json!({"status": "ready"}),
    );
    let out = run_with_stub(&dir, &config, &["agent", "coverage", "--json"]);
    assert!(out.status.success(), "{}", text(&out));
    let report = json(&out);
    let worker = &report["worker"];
    assert_ne!(
        worker["status"], "observed",
        "索引读不出来时不得声称已观测：{worker}"
    );
    assert_eq!(worker["status"], "needs_backend", "{worker}");
    let reason = worker["reason"].as_str().unwrap_or("");
    assert!(
        reason.contains("operation_index"),
        "降级必须写明原因：{worker}"
    );
}
