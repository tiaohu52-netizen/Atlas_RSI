//! MCP 面的集成测试：共享夹具留在本文件，被测职责分到同目录下的子模块。
//!
//! 夹具（临时目录、MCP 客户端、原生二进制）是所有场景共用的，因此留在根；
//! 每个场景文件只写它自己那一条被测职责。

mod common;

#[path = "agent_mcp/diagnostics.rs"]
mod diagnostics;
#[path = "agent_mcp/mcp_surface.rs"]
mod mcp_surface;
#[path = "agent_mcp/task_lifecycle.rs"]
mod task_lifecycle;
#[path = "agent_mcp/trajectory.rs"]
mod trajectory;

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct FixtureDir(PathBuf);

impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Client {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u64,
}

impl Client {
    fn start(binary: &Path, workspace: &Path) -> Self {
        Self::start_with(binary, workspace, &[])
    }

    /// Start the server with extra arguments, for example a task root.
    fn start_with(binary: &Path, workspace: &Path, extra: &[&str]) -> Self {
        let mut process = native(binary, workspace)
            .args(extra)
            .args(["agent", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = process.stdin.take().unwrap();
        let output = BufReader::new(process.stdout.take().unwrap());
        Self {
            process,
            input,
            output,
            id: 0,
        }
    }

    fn send(&mut self, message: Value) {
        writeln!(self.input, "{message}").unwrap();
        self.input.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(json!({"jsonrpc":"2.0", "id":self.id, "method":method, "params":params}));
        let mut line = String::new();
        assert!(
            self.output.read_line(&mut line).unwrap() > 0,
            "MCP stdout closed"
        );
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["id"], self.id);
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }

    /// Call a tool that is expected to fail and hand back the error text.
    fn tool_error(&mut self, name: &str, arguments: Value) -> String {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(reply["isError"], true, "{reply}");
        reply["content"][0]["text"].as_str().unwrap().to_string()
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(reply["isError"], false, "{reply}");
        assert_eq!(
            serde_json::from_str::<Value>(reply["content"][0]["text"].as_str().unwrap()).unwrap(),
            reply["structuredContent"]
        );
        reply["structuredContent"].clone()
    }

    fn finish(self) {
        drop(self.input);
        assert!(self.process.wait_with_output().unwrap().status.success());
    }
}

fn native(binary: &Path, workspace: &Path) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(workspace).env("PATH", "");
    for variable in [
        "ATLAS_ROOT",
        "ATLAS_WORK",
        "ATLAS_STORE",
        "ATLAS_WORKER",
        "ATLAS_PYTHON",
        "ATLAS_BIN",
        "ATLAS_COMPOSITIONS",
        "ATLAS_MATH_METHODS",
    ] {
        command.env_remove(variable);
    }
    command
}

fn await_task(agent: &mut Client, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let status = agent.tool("atlas_task", json!({"action":"show", "id":id}));
        if status["status"] == "completed" {
            return status;
        }
        assert!(
            matches!(status["status"].as_str(), Some("ready" | "running"))
                && Instant::now() < deadline,
            "{status}"
        );
        thread::sleep(Duration::from_millis(30));
    }
}

fn readout(values: [f64; 2]) -> Value {
    json!({
        "kind": "inline",
        "value": {
            "schema": "atlas.explore_readout/1",
            "value": {
                "key": "activation", "kind": "vector", "unit": "count", "shape": [2],
                "values": values,
                "caliber": {"estimator":"e", "rowset":"r", "n":1, "aggregation":"mean", "scope":"mcp", "extra":{}}
            }
        }
    })
}

/// The binary under test. `ATLAS_TEST_BINARY` lets the same test run against an older
/// build, which is how the new-surface test shows its red state.
fn test_binary() -> PathBuf {
    match std::env::var("ATLAS_TEST_BINARY") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_BIN_EXE_atlas")),
    }
}

/// 清掉所属进程已退出的共享副本：只动本命名约定下的文件。
#[cfg(unix)]
fn drop_dead_shared_binaries(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|name| name.strip_prefix("atlas-cli-bin-"))
            .and_then(|rest| rest.parse::<u32>().ok())
        else {
            continue;
        };
        if pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
            let _ = fs::remove_file(entry.path());
        }
    }
}

#[cfg(not(unix))]
fn drop_dead_shared_binaries(_dir: &Path) {}

/// 共享测试二进制：每个进程只拷一次，各工作区再硬链接过去。
///
/// 跨设备时 `hard_link` 必然失败，逐个工作区各拷一份被测二进制会把临时盘写满：
/// 副本放在 `temp_dir()` 下，与工作区同设备，因此每个工作区只需一次硬链接。
fn shared_test_binary() -> &'static Path {
    static SHARED: OnceLock<PathBuf> = OnceLock::new();
    SHARED.get_or_init(|| {
        let dir = std::env::temp_dir();
        drop_dead_shared_binaries(&dir);
        let path = dir.join(format!("atlas-cli-bin-{}", std::process::id()));
        let _ = fs::remove_file(&path);
        fs::copy(test_binary(), &path)
            .unwrap_or_else(|error| panic!("共享测试二进制写不出来：{}（{error}）", path.display()));
        path
    })
    .as_path()
}

/// 把被测二进制放进工作区：同设备直接硬链接，跨设备走共享副本再硬链接。
fn surface_binary(workspace: &Path) -> PathBuf {
    let binary = workspace.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    if fs::hard_link(test_binary(), &binary).is_err() {
        let shared = shared_test_binary();
        if fs::hard_link(shared, &binary).is_err() {
            fs::copy(shared, &binary).unwrap();
        }
    }
    binary
}
