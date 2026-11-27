//! Persistent multi-request NDJSON Worker session and `WorkerBridge` adapter.
//!
//! Eliminates repeated Python + PyTorch cold-starts across multi-step tasks and
//! `SharedPlan` evaluations while preserving identical NDJSON protocol semantics,
//! version stamping, and `GenerationRelay` telemetry.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use atlas_assembly::{SharedWorkerExecutor, TypedValue, WorkerCall};
use serde_json::{Map, Value};

use super::{
    attach_runtime_flags, configure_worker_environment, locate_worker, python_command,
    stamp_protocol_version, LineTracker,
};
use crate::{Args, Fault};

struct ProcessHandle {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl ProcessHandle {
    fn shutdown(mut self) {
        drop(self.stdin);
        let _ = self.child.wait();
    }
}

/// Persistent Python Worker process exchanging line-delimited NDJSON frames.
pub(crate) struct WorkerSession {
    options: BTreeMap<String, String>,
    store: Option<PathBuf>,
    task_root: Option<PathBuf>,
    stderr_log: Option<PathBuf>,
    process: Mutex<Option<ProcessHandle>>,
}

/// Outcome returned by a single request executed on `WorkerSession`.
pub(crate) struct WorkerOutcome {
    pub(crate) command_exit: Option<i64>,
    pub(crate) done_output: Option<TypedValue>,
}

impl WorkerSession {
    pub(crate) fn new(
        options: BTreeMap<String, String>,
        store: Option<PathBuf>,
        task_root: Option<PathBuf>,
        stderr_log: Option<PathBuf>,
    ) -> Self {
        Self {
            options,
            store,
            task_root,
            stderr_log,
            process: Mutex::new(None),
        }
    }

    fn spawn(&self) -> Result<ProcessHandle, Fault> {
        let args = Args {
            positional: Vec::new(),
            flags: self.options.clone(),
            switches: Vec::new(),
        };
        let script = locate_worker(args.flag("worker"))?;
        let python = python_command(args.flag("python"));
        let mut cmd = Command::new(&python);
        cmd.arg(&script);
        attach_runtime_flags(&mut cmd, &args);
        configure_worker_environment(&mut cmd)?;
        if let Some(store) = &self.store {
            cmd.env("ATLAS_STORE", store);
        }
        if let Some(task_root) = &self.task_root {
            cmd.env("ATLAS_TASK_ROOT", task_root);
        }
        let stderr = match &self.stderr_log {
            Some(path) => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| Fault::Runtime(format!("创建 worker 日志目录失败：{e}")))?;
                }
                let file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|e| Fault::Runtime(format!("打开 worker 日志失败：{e}")))?;
                Stdio::from(file)
            }
            None => Stdio::inherit(),
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()
            .map_err(|err| {
                Fault::Runtime(format!(
                    "起不来常驻 worker（{python} {}）：{err}",
                    script.display()
                ))
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Fault::Runtime("拿不到常驻 worker 的 stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Fault::Runtime("拿不到常驻 worker 的 stdout".to_string()))?;
        Ok(ProcessHandle {
            child,
            stdin: BufWriter::new(stdin),
            stdout: BufReader::new(stdout),
        })
    }

    /// Execute one JSON request against the resident worker, streaming raw NDJSON lines to `output`.
    pub(crate) fn call_to(
        &self,
        request: &Value,
        mut output: impl Write,
        task_root: Option<&Path>,
    ) -> Result<WorkerOutcome, Fault> {
        if !request.is_object() {
            return Err(Fault::Usage("worker 请求必须是 JSON 对象".into()));
        }
        if request.get("op").and_then(Value::as_str) == Some("live") {
            return Err(Fault::Usage(
                "在线生成需要驻留 Worker。请连接 Atlas 工作台并使用 atlas agent live 发送会话请求"
                    .into(),
            ));
        }
        let wire = stamp_protocol_version(&request.to_string());
        let mut guard = self
            .process
            .lock()
            .map_err(|_| Fault::Runtime("worker 会话锁已损坏".into()))?;
        if guard
            .as_mut()
            .is_some_and(|handle| matches!(handle.child.try_wait(), Ok(Some(_))))
        {
            if let Some(old) = guard.take() {
                old.shutdown();
            }
        }
        if guard.is_none() {
            *guard = Some(self.spawn()?);
        }
        let handle = guard.as_mut().expect("worker handle initialized");
        if let Err(err) = handle
            .stdin
            .write_all(wire.as_bytes())
            .and_then(|_| handle.stdin.write_all(b"\n"))
            .and_then(|_| handle.stdin.flush())
        {
            if let Some(old) = guard.take() {
                old.shutdown();
            }
            return Err(Fault::Runtime(format!("写请求给常驻 worker 失败：{err}")));
        }

        let mut tracker = LineTracker::new(&wire, task_root.or(self.task_root.as_deref()));
        let mut done_output = None;
        let mut error_message = None;
        let mut line = String::new();
        loop {
            line.clear();
            let read = handle
                .stdout
                .read_line(&mut line)
                .map_err(|err| Fault::Runtime(format!("读常驻 worker 输出失败：{err}")))?;
            if read == 0 {
                if let Some(old) = guard.take() {
                    old.shutdown();
                }
                return Err(Fault::Runtime(
                    "常驻 worker 在发送 done/error 前提前退出".into(),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            tracker.observe(trimmed);
            writeln!(output, "{trimmed}")
                .and_then(|()| output.flush())
                .map_err(|err| Fault::Runtime(format!("写 worker 响应失败：{err}")))?;
            if let Ok(doc) = serde_json::from_str::<Value>(trimmed) {
                if let Some(out) = doc.pointer("/done/output") {
                    if let Ok(typed) = serde_json::from_value::<TypedValue>(out.clone()) {
                        done_output = Some(typed);
                    }
                }
                if let Some(err) = doc.get("error") {
                    let msg = err
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| err.to_string());
                    error_message = Some(msg);
                }
            }
            if tracker.done || tracker.error {
                break;
            }
        }
        if let Some(problem) = tracker.broken {
            return Err(Fault::Runtime(format!(
                "worker 输出有一行不符合协议 §1.2：{problem}"
            )));
        }
        if tracker.error {
            return Err(Fault::Runtime(
                error_message.unwrap_or_else(|| "worker 回了 error 行".to_string()),
            ));
        }
        Ok(WorkerOutcome {
            command_exit: tracker.command_exit,
            done_output,
        })
    }

    /// Execute one `WorkerCall` from `SharedPlan` or `WorkerOperationAdapter`.
    pub(crate) fn bridge_call(&self, call: &WorkerCall) -> Result<TypedValue, String> {
        let request = build_bridge_request(call);
        let mut sink = Vec::new();
        let outcome = self
            .call_to(&request, &mut sink, self.task_root.as_deref())
            .map_err(|fault| fault.to_string())?;
        if let Some(code) = outcome.command_exit {
            return Err(format!("worker `{}` 返回退出码 {code}", call.op));
        }
        outcome.done_output.ok_or_else(|| {
            format!(
                "worker `{}` 未返回类型化 done.output（期望 {}）",
                call.op, call.output_schema
            )
        })
    }
}

impl Drop for WorkerSession {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.process.lock() {
            if let Some(handle) = guard.take() {
                handle.shutdown();
            }
        }
    }
}

fn build_bridge_request(call: &WorkerCall) -> Value {
    let raw_op = call
        .op
        .strip_prefix("worker.")
        .unwrap_or(call.op.as_str());
    let op = if let Some((base, _mode)) = raw_op.strip_prefix("worker_mode:").unwrap_or(raw_op).split_once('/') {
        base
    } else {
        raw_op
    };
    let mut map = Map::new();
    // Unpack inline JSON `request` fields first, then apply explicit typed roles / fixed_request
    // discriminators so mode discriminators can never be overridden by an unpacked `request`.
    if let Some(typed) = call.inputs.get("request") {
        if let Some(obj) = typed.value.as_object() {
            for (k, v) in obj {
                map.insert(k.clone(), v.clone());
            }
        }
    }
    for (role, typed) in &call.inputs {
        if role == "request" && typed.value.is_object() {
            continue;
        }
        map.insert(role.clone(), typed.value.clone());
    }
    map.insert("op".into(), Value::String(op.to_string()));
    if !call.output_schema.trim().is_empty() && call.output_schema != "application/json" {
        map.entry("output_contract".to_string())
            .or_insert_with(|| Value::String(call.output_schema.clone()));
    }
    Value::Object(map)
}

/// Construct a lazy `SharedWorkerExecutor` that spawns `WorkerSession` only on the first call.
pub(crate) fn lazy_shared_executor(
    store: Option<&Path>,
    task_root: Option<&Path>,
) -> SharedWorkerExecutor {
    let session = Arc::new(WorkerSession::new(
        BTreeMap::new(),
        store.map(Path::to_path_buf),
        task_root.map(Path::to_path_buf),
        None,
    ));
    Arc::new(move |call: &WorkerCall| session.bridge_call(call))
}
