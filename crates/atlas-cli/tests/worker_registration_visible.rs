//! W201：Worker 目录登记失败与自动提升失败不许折成「没有 / 成功」。
//!
//! 每条断言都跑真实的 atlas 二进制。伪 Worker 是按 W201_STUB 回应的只读桩，
//! 写在测试自己的临时目录里，不进发布树；桩只回答 ping 与调用，不碰仓库。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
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
    let dir = std::env::temp_dir().join(format!("atlas-w201-{tag}-{}-{n}", std::process::id()));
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

config = json.loads(os.environ["W201_STUB"])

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
                "module": "w201_stub",
                "ports": {"output": output_schema},
                "effect": "read"
            }
        }
    })
}

/// 一次真实的 CLI 运行：Worker 换成桩，工作根落在测试自己的临时目录。
fn run_with_stub(dir: &Path, config: &str, args: &[&str]) -> Output {
    let stub = write_file(dir, "stub_worker.py", STUB);
    let work = dir.join("work");
    std::fs::create_dir_all(&work).expect("create work root");
    let out = Command::new(atlas_bin())
        .current_dir(workspace_root())
        .args(args)
        .env("W201_STUB", config)
        .env("ATLAS_WORKER", &stub)
        .env("ATLAS_WORK", &work)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("run atlas");
    let _ = std::fs::remove_file(&stub);
    out
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn valid_inventory(output_schema: &str) -> serde_json::Value {
    serde_json::json!({
        "operations": ["catalog_probe", "crystal_probe"],
        "operation_index": [
            worker_row("worker.catalog_probe", "catalog_probe", output_schema),
            worker_row("worker.crystal_probe", "crystal_probe", "atlas.plan_crystal/1")
        ],
        "mode_index": []
    })
}

/// 1. 登记失败不得折成「目录里没有这个操作」：调用方必须看到登记本身失败。
#[test]
fn worker_registration_failure_is_not_reported_as_an_unknown_operation() {
    let dir = temp_dir("registration");
    let request = write_file(
        &dir,
        "invoke.json",
        &serde_json::json!({"operation": "worker.catalog_probe", "inputs": {}}).to_string(),
    );
    // 这一行缺 extensions.worker：WorkerMetadata::from_index 无法解析，登记必须失败。
    let broken = stub_config(
        serde_json::json!({
            "operations": ["catalog_probe"],
            "operation_index": [{"id": "worker.catalog_probe", "status": "ready"}],
            "mode_index": []
        }),
        serde_json::json!({"status": "ready", "output": {"schema": "atlas.value.json/1", "value": {"probe": true}}}),
    );
    let broken_out = run_with_stub(
        &dir,
        &broken,
        &["component", "invoke", request.to_str().expect("utf-8")],
    );
    let broken_text = text(&broken_out);
    assert!(
        !broken_out.status.success(),
        "登记失败时调用不能成功：{broken_text}"
    );
    assert!(
        broken_text.contains("声明无效"),
        "必须报告登记失败本身，而不是「目录里没有这个操作」：{broken_text}"
    );
    assert!(
        !broken_text.contains("unknown_operation"),
        "登记失败不得被折成未知操作：{broken_text}"
    );

    // 对照：同一请求在声明完好时必须跑通，证明上面的失败来自登记本身。
    let healthy = stub_config(
        valid_inventory("atlas.value.json/1"),
        serde_json::json!({"status": "ready", "output": {"schema": "atlas.value.json/1", "value": {"probe": true}}}),
    );
    let healthy_out = run_with_stub(
        &dir,
        &healthy,
        &["component", "invoke", request.to_str().expect("utf-8")],
    );
    let healthy_text = text(&healthy_out);
    assert!(
        healthy_out.status.success(),
        "声明完好时同一请求必须成功：{healthy_text}"
    );
    assert!(
        healthy_text.contains("\"status\": \"ready\""),
        "声明完好时必须得到 ready：{healthy_text}"
    );
}

fn task_request(id: &str, goal: &str, steps: serde_json::Value) -> String {
    serde_json::json!({
        "schema": "atlas.agent_task_request/1",
        "id": id,
        "goal": goal,
        "budget": 4,
        "auto_promote": true,
        "steps": steps
    })
    .to_string()
}

fn invoke_step(id: &str) -> String {
    serde_json::json!({
        "id": id,
        "kind": "invoke",
        "invocation": {"operation": "worker.crystal_probe", "inputs": {}}
    })
    .to_string()
}

fn unparseable_crystal() -> String {
    stub_config(
        valid_inventory("atlas.value.json/1"),
        serde_json::json!({"status": "ready", "output": {"schema": "atlas.plan_crystal/1", "value": {"threshold": "bad"}}}),
    )
}

/// 2. 单步提升失败必须落进任务记录（step.rs 的任务级传播）。
#[test]
fn task_step_promotion_failure_reaches_the_task_record() {
    let dir = temp_dir("step-promote");
    let root = dir.join("tasks");
    std::fs::create_dir_all(&root).expect("create tasks root");
    let task_path = write_file(&dir, "task.json", &task_request("w201:step", "单步提升失败", serde_json::json!([])));
    let step_path = write_file(&dir, "step.json", &invoke_step("probe"));
    let created = run_with_stub(
        &dir,
        &unparseable_crystal(),
        &["agent", "--root", root.to_str().expect("utf-8"), "create", task_path.to_str().expect("utf-8")],
    );
    assert!(created.status.success(), "{}", text(&created));
    let queued = run_with_stub(
        &dir,
        &unparseable_crystal(),
        &["agent", "--root", root.to_str().expect("utf-8"), "queue", "w201:step", step_path.to_str().expect("utf-8")],
    );
    assert!(queued.status.success(), "{}", text(&queued));
    let ran = run_with_stub(
        &dir,
        &unparseable_crystal(),
        &["agent", "--root", root.to_str().expect("utf-8"), "run", "w201:step"],
    );
    let body = text(&ran);
    assert!(
        body.contains("Error") && body.contains("plan_crystal"),
        "提升失败必须记进任务步骤，并写明原因：{body}"
    );
    assert!(
        !body.contains("  probe  Ready"),
        "提升失败的那一步不得记成 Ready：{body}"
    );
}

/// 3. 并行批次的提升失败必须中止运行（run.rs 的任务级传播）。
#[test]
fn parallel_batch_promotion_failure_aborts_the_run() {
    let dir = temp_dir("parallel-promote");
    let root = dir.join("tasks");
    std::fs::create_dir_all(&root).expect("create tasks root");
    let task_path = write_file(&dir, "task.json", &task_request("w201:parallel", "并行提升失败", serde_json::json!([])));
    let step_a = write_file(&dir, "step_a.json", &invoke_step("probe_a"));
    let step_b = write_file(&dir, "step_b.json", &invoke_step("probe_b"));
    for created in [
        run_with_stub(&dir, &unparseable_crystal(), &["agent", "--root", root.to_str().expect("utf-8"), "create", task_path.to_str().expect("utf-8")]),
    ] {
        assert!(created.status.success(), "{}", text(&created));
    }
    for step in [&step_a, &step_b] {
        let queued = run_with_stub(
            &dir,
            &unparseable_crystal(),
            &["agent", "--root", root.to_str().expect("utf-8"), "queue", "w201:parallel", step.to_str().expect("utf-8")],
        );
        assert!(queued.status.success(), "{}", text(&queued));
    }
    let ran = run_with_stub(
        &dir,
        &unparseable_crystal(),
        &["agent", "--root", root.to_str().expect("utf-8"), "run", "w201:parallel", "--parallel", "2"],
    );
    let body = text(&ran);
    assert!(
        !ran.status.success(),
        "并行批次的提升失败必须让运行失败：{body}"
    );
    assert!(
        body.contains("plan_crystal"),
        "中止时必须写明提升失败的原因：{body}"
    );
}
