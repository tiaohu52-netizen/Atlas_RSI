//! `atlas backend` 的端到端闸：单一二进制入口 + 真实子进程 + 真实产物。
//!
//! 这里不测某个模型 / 某个框架，只测协议本身：解析、调用、结果回显、
//! 无能力时的诚实降级。后端用 `sh` 冒充，证明 Atlas 不依赖 Python 或任何框架。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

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
        "atlas-cli-backend-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("registry")).unwrap();
    dir
}

fn result_body(backend: &str, quantity: &str, pathway: &str, model: &str) -> String {
    format!(
        "{{\"schema\":\"atlas.backend_result/1\",\
         \"identity\":{{\"backend\":\"{backend}\",\"quantity\":\"{quantity}\",\"pathway\":\"{pathway}\",\"model\":\"{model}\"}},\
         \"status\":\"ok\",\"value\":7,\"unit\":\"count\"}}"
    )
}

fn write_fixture(dir: &Path) -> PathBuf {
    let manifest = json!({
        "schema": "atlas.backend/1",
        "id": "fixture",
        "kind": "test",
        "transport": {
            "kind": "exec",
            "command": ["sh", "-c", format!("printf '%s' '{}'", result_body("fixture", "q", "p", "m"))]
        },
        "capabilities": [{
            "quantity": "q",
            "pathways": ["p"],
            "units": ["count"]
        }]
    });
    fs::write(
        dir.join("registry/fixture.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let request = json!({
        "schema": "atlas.backend_request/1",
        "backend": "fixture",
        "quantity": "q",
        "pathway": "p",
        "model": {"id": "m"},
        "unit": "count"
    });
    let path = dir.join("request.json");
    fs::write(&path, serde_json::to_string_pretty(&request).unwrap()).unwrap();
    path
}

fn atlas() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_atlas"));
    command.current_dir(workspace_root());
    command
}

#[test]
fn run_executes_an_external_backend_and_writes_a_result() {
    let dir = temp_dir("run");
    let request = write_fixture(&dir);
    let out = dir.join("result.json");
    let output = atlas()
        .arg("backend")
        .arg("run")
        .arg("--dir")
        .arg(dir.join("registry"))
        .arg("--request")
        .arg(&request)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "run 失败：{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(result["status"], "ok");
    assert_eq!(result["value"], 7);
    assert_eq!(result["unit"], "count");
    assert_eq!(result["identity"]["backend"], "fixture");
    assert_eq!(result["provenance"]["exit_code"], 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unsupported_quantity_is_needs_backend_not_a_crash() {
    let dir = temp_dir("missing");
    let request = write_fixture(&dir);
    let mut value: Value = serde_json::from_str(&fs::read_to_string(&request).unwrap()).unwrap();
    value["quantity"] = json!("no.such.quantity");
    fs::write(&request, serde_json::to_string_pretty(&value).unwrap()).unwrap();
    let output = atlas()
        .arg("backend")
        .arg("run")
        .arg("--dir")
        .arg(dir.join("registry"))
        .arg("--request")
        .arg(&request)
        .output()
        .unwrap();
    assert!(output.status.success());
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "needs_backend");
    assert!(result["reason"]
        .as_str()
        .unwrap()
        .contains("未声明 quantity"));
    assert!(result.get("value").is_none());
    let _ = fs::remove_dir_all(&dir);
}
