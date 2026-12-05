//! `exec` 传输：把请求写成 JSON 交给子进程，读回一条 JSON 结果。
//!
//! 约定（`atlas.backend/1` 的 exec 协议）：
//! - stdin：一条 `atlas.backend_request/1`（写完即关闭）；
//! - stdout：**只**写一条 `atlas.backend_result/1`，日志一律走 stderr；
//! - 环境变量 `ATLAS_BACKEND_ID` / `ATLAS_BACKEND_KIND` / `ATLAS_BACKEND_TRANSPORT`
//!   由 Atlas 注入，供后端回显身份；
//! - 退出码非 0、超时、stdout 不合契约、identity 与请求不一致 → 一律 `error`，
//!   并把实际 exit code / stderr 尾部写进 provenance。
//!
//! 不支持的 transport（`http` / `hf-transformers` / 任意）**不是**错误：
//! 它会解析成功，但调用时如实返回 `needs_backend` —— Atlas 没有实现就是没有实现。

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Map;

use crate::contract::{
    BackendManifest, BackendRequest, BackendResult, BackendStatus, ResultProvenance,
};
use crate::registry::BackendEntry;

/// stderr 只保留尾部这么多字节（足够定位失败，又不会把日志全塞进产物）。
const STDERR_TAIL_LIMIT: usize = 8 * 1024;
/// 错误原因里最多展示这么多字符的 stdout。
const STDOUT_HEAD_LIMIT: usize = 512;
/// 子进程退出状态的轮询间隔。
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// 调用一个后端；任何失败都返回一条带 provenance 的合成结果，不返回 `Err`。
///
/// `timeout` 优先于 manifest 里的 `transport.timeout_ms`；两者都没有则不设超时。
pub fn invoke(
    entry: &BackendEntry,
    request: &BackendRequest,
    timeout: Option<Duration>,
) -> BackendResult {
    let manifest = &entry.manifest;

    if manifest.transport.kind.as_str() == "internal" {
        return crate::internal::invoke(entry, request);
    }

    let base = base_provenance(manifest);

    if manifest.transport.kind.as_str() != "exec" {
        return BackendResult::synthesized(
            request,
            BackendStatus::NeedsBackend,
            format!(
                "transport `{}` 尚未由本运行时实现；请提供一个 exec 适配器（任何语言），或注册能执行该 transport 的后端",
                manifest.transport.kind
            ),
            base,
        );
    }
    if manifest.transport.command.is_empty() {
        return BackendResult::synthesized(
            request,
            BackendStatus::Error,
            "transport.kind=exec 但 command 为空；manifest 未给出可执行 argv".to_string(),
            base,
        );
    }

    let timeout = timeout.or(manifest.transport.timeout_ms.map(Duration::from_millis));

    let payload = match serde_json::to_vec(request) {
        Ok(bytes) => bytes,
        Err(err) => {
            let mut provenance = base;
            provenance.elapsed_ms = Some(0);
            return BackendResult::synthesized(
                request,
                BackendStatus::Error,
                format!("请求序列化失败：{err}"),
                provenance,
            );
        }
    };

    let capture = match run(manifest, &payload, timeout) {
        Ok(capture) => capture,
        Err(failure) => {
            let mut provenance = base;
            provenance.exit_code = failure.exit_code;
            provenance.elapsed_ms = Some(failure.elapsed_ms);
            provenance.stderr_tail = failure.stderr_tail;
            return BackendResult::synthesized(
                request,
                BackendStatus::Error,
                failure.reason,
                provenance,
            );
        }
    };

    let mut provenance = base;
    provenance.exit_code = capture.exit_code;
    provenance.elapsed_ms = Some(capture.elapsed_ms);
    provenance.stderr_tail = capture.stderr_tail;

    let text = capture.stdout;
    let trimmed = text.trim();

    if trimmed.is_empty() {
        return BackendResult::synthesized(
            request,
            BackendStatus::Error,
            "后端 stdout 为空；exec 后端必须在 stdout 写一条 atlas.backend_result/1 JSON，日志走 stderr"
                .to_string(),
            provenance,
        );
    }
    let parsed: BackendResult = match serde_json::from_str(trimmed) {
        Ok(result) => result,
        Err(err) => {
            return BackendResult::synthesized(
                request,
                BackendStatus::Error,
                format!(
                    "后端 stdout 不是 atlas.backend_result/1：{err}；stdout 头部：`{}`",
                    head(trimmed, STDOUT_HEAD_LIMIT)
                ),
                provenance,
            );
        }
    };

    let violations = parsed.violations_against(request);
    if !violations.is_empty() {
        return BackendResult::synthesized(
            request,
            BackendStatus::Error,
            format!("后端结果不合格：{}", violations.join("；")),
            provenance,
        );
    }

    let mut result = parsed;
    fill_provenance(&mut result.provenance, manifest, &provenance);
    result
}

/// 一次 exec 调用的原始捕获（stdout 未解析）。
#[derive(Debug, Clone, PartialEq)]
pub struct ExecCapture {
    /// 子进程 stdout 全文。
    pub stdout: String,
    /// stderr 尾部（最多 [`STDERR_TAIL_LIMIT`] 字节）。
    pub stderr_tail: String,
    /// 退出码；被信号终止时为 `None`。
    pub exit_code: Option<i32>,
    /// 从 spawn 到回收的实际耗时。
    pub elapsed_ms: u64,
}

/// exec 调用失败（起不来 / 超时 / 非零退出 / 写 stdin 失败）。
#[derive(Debug, Clone, PartialEq)]
pub struct ExecFailure {
    /// 人读原因。
    pub reason: String,
    /// 退出码；没有子进程时为 `None`。
    pub exit_code: Option<i32>,
    /// 实际耗时。
    pub elapsed_ms: u64,
    /// stderr 尾部。
    pub stderr_tail: String,
}

/// 按 manifest 的 transport 启动一个子进程，写入 payload，读回 stdout。
///
/// 这是 `exec` 传输的**唯一**执行原语；`atlas backend run` 与
/// `atlas compute run --backend` 都经过它。调用方负责解释 stdout
/// （backend_result 或 computation_result），这里不猜协议。
pub fn run(
    manifest: &BackendManifest,
    payload: &[u8],
    timeout: Option<Duration>,
) -> Result<ExecCapture, ExecFailure> {
    if manifest.transport.command.is_empty() {
        return Err(ExecFailure {
            reason: "transport.kind=exec 但 command 为空；manifest 未给出可执行 argv".to_string(),
            exit_code: None,
            elapsed_ms: 0,
            stderr_tail: String::new(),
        });
    }

    // 命令首参的 `$ATLAS_PYTHON` 是**解释器声明**：展开为 ATLAS_PYTHON 环境变量，
    // 未设置时按平台取默认（python3 / python——与 CLI worker 侧 `python_command`
    // 同一规则；atlas-backend 不依赖 atlas-cli，此处是同语义的平台缺省，两边注释互指）。
    // 只认这一个字面 token，不做通用 `${VAR}` 展开：exec 命令不是 shell。
    let argv0 = if manifest.transport.command[0] == "$ATLAS_PYTHON" {
        std::env::var("ATLAS_PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".to_string()
            } else {
                "python3".to_string()
            }
        })
    } else {
        manifest.transport.command[0].clone()
    };
    let mut command = Command::new(&argv0);
    command.args(&manifest.transport.command[1..]);
    for (key, value) in &manifest.transport.env {
        command.env(key, value);
    }
    command.env("ATLAS_BACKEND_ID", &manifest.id);
    command.env("ATLAS_BACKEND_KIND", manifest.kind.as_str());
    command.env("ATLAS_BACKEND_TRANSPORT", manifest.transport.kind.as_str());
    if let Some(cwd) = &manifest.transport.cwd {
        command.current_dir(cwd);
    }
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let started = Instant::now();
    let mut child = command.spawn().map_err(|err| ExecFailure {
        reason: format!(
            "起不来后端 `{}`（{}）：{err}",
            manifest.id, manifest.transport.command[0]
        ),
        exit_code: None,
        elapsed_ms: 0,
        stderr_tail: String::new(),
    })?;

    let mut write_error: Option<String> = None;
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin
            .write_all(payload)
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
        {
            write_error = Some(err.to_string());
        }
    }

    let stdout_reader = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            bytes
        })
    });
    let stderr_reader = child
        .stderr
        .take()
        .map(|mut pipe| thread::spawn(move || read_tail(&mut pipe, STDERR_TAIL_LIMIT)));

    let deadline = timeout.map(|limit| started + limit);
    let mut timed_out = false;
    let mut wait_error: Option<String> = None;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if deadline
                    .map(|limit| Instant::now() >= limit)
                    .unwrap_or(false)
                {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().ok();
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(err) => {
                wait_error = Some(err.to_string());
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let stdout = stdout_reader
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr_tail = stderr_reader
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let exit_code = exit_status.and_then(|status| status.code());
    let fail = |reason: String| ExecFailure {
        reason,
        exit_code,
        elapsed_ms,
        stderr_tail: stderr_tail.clone(),
    };

    if timed_out {
        let limit = timeout.unwrap_or_default().as_millis();
        return Err(fail(format!(
            "超过 {limit} ms 超时；已终止子进程，结果不可用"
        )));
    }
    if let Some(err) = wait_error {
        return Err(fail(format!("等待子进程结束失败：{err}")));
    }
    if let Some(err) = write_error {
        return Err(fail(format!("把请求写进子进程 stdin 失败：{err}")));
    }
    if let Some(status) = exit_status {
        if !status.success() {
            let reason = match status.code() {
                Some(code) => {
                    format!("子进程退出码 {code}；结果不可用（stderr 尾部见 provenance）")
                }
                None => "子进程被信号终止；结果不可用（stderr 尾部见 provenance）".to_string(),
            };
            return Err(fail(reason));
        }
    }

    Ok(ExecCapture {
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr_tail,
        exit_code,
        elapsed_ms,
    })
}

fn base_provenance(manifest: &BackendManifest) -> ResultProvenance {
    ResultProvenance {
        backend: manifest.id.clone(),
        backend_kind: manifest.kind.as_str().to_string(),
        transport: manifest.transport.kind.clone(),
        command: manifest.transport.command.clone(),
        exit_code: None,
        elapsed_ms: None,
        stderr_tail: String::new(),
        meta: Map::new(),
    }
}

/// 用**实际观测值**覆盖后端自报的执行字段；后端自己的补充留在 `meta`。
fn fill_provenance(
    reported: &mut ResultProvenance,
    manifest: &BackendManifest,
    observed: &ResultProvenance,
) {
    if reported.backend.is_empty() {
        reported.backend = manifest.id.clone();
    }
    if reported.backend_kind.is_empty() {
        reported.backend_kind = manifest.kind.as_str().to_string();
    }
    reported.transport = manifest.transport.kind.clone();
    reported.command = manifest.transport.command.clone();
    reported.exit_code = observed.exit_code;
    reported.elapsed_ms = observed.elapsed_ms;
    reported.stderr_tail = observed.stderr_tail.clone();
}

fn read_tail(pipe: &mut impl Read, limit: usize) -> String {
    let mut tail: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                tail.extend_from_slice(&chunk[..read]);
                if tail.len() > limit {
                    let drop = tail.len() - limit;
                    tail.drain(..drop);
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&tail).into_owned()
}

fn head(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

#[cfg(test)]
mod tests;
