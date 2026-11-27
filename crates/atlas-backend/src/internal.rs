//! `internal` 传输：Atlas 在自己的进程里完成算术。
//!
//! 与 `exec` 走完全相同的请求 / 结果契约：identity 回显、跨字段校验、
//! provenance 都不是特例。差别只在执行位置 —— 不 spawn 子进程，而是查
//! Atlas 已注册的 handler。
//!
//! handler 名是开放词表；只有已注册的算术才会被执行。未注册的 handler
//! 报 `error`，不会静默退回外部后端，也不会补 0。
//!
//! 当前内置的算术刻意保持最小：`corpus.file` 只做文件字节数、行数、
//! Unicode 字符数与不同行数。所有量都按真实文件内容计算；字符数与不同行数
//! 要求输入是合法 UTF-8，不能读取或解码时如实报 `error`。

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use atlas_core::{OpenName, Unit};
use serde_json::{json, Map, Value};

use crate::contract::{
    ComponentProtocol,BackendRequest, BackendResult, BackendStatus, ResultProvenance};
use crate::registry::BackendEntry;
use crate::SCHEMA_BACKEND_RESULT;

/// Atlas 进程内已注册的 handler 名（开放词表；这里只列当前实现）。
const HANDLERS: &[&str] = &["corpus.file"];

/// 一次内部算术的返回值；由 [`invoke`] 包装成 wire 结果。
struct InternalOutput {
    status: BackendStatus,
    value: Option<Value>,
    unit: Option<Unit>,
    reason: Option<String>,
}

impl InternalOutput {
    fn ok(value: Value, unit: Unit) -> Self {
        Self {
            status: BackendStatus::Ok,
            value: Some(value),
            unit: Some(unit),
            reason: None,
        }
    }

    fn error(reason: impl Into<String>) -> Self {
        Self {
            status: BackendStatus::Error,
            value: None,
            unit: None,
            reason: Some(reason.into()),
        }
    }

    fn needs_backend(reason: impl Into<String>) -> Self {
        Self {
            status: BackendStatus::NeedsBackend,
            value: None,
            unit: None,
            reason: Some(reason.into()),
        }
    }
}

/// 调用一个 internal 后端；任何失败都返回带 provenance 的结果，不返回 `Err`。
pub fn invoke(entry: &BackendEntry, request: &BackendRequest) -> BackendResult {
    let manifest = &entry.manifest;
    let handler = manifest.transport.handler.as_deref().unwrap_or("").trim();
    if handler.is_empty() {
        let mut provenance = provenance_of(&manifest.id, manifest.kind.as_str(), handler);
        provenance.elapsed_ms = Some(0);
        return BackendResult::synthesized(
            request,
            BackendStatus::Error,
            "transport.kind=internal 但 handler 为空；manifest 未给出可执行的内部算术".to_string(),
            provenance,
        );
    }
    run(handler, &manifest.id, manifest.kind.as_str(), request)
}

/// 直接按 handler 名调用 Atlas 进程内的算术，不需要 manifest。
///
/// 这是给 `atlas.compute` 这类内部消费方用的：它们知道要用哪段算术，
/// 不需要为了调用它先伪造一份后端声明。身份仍如实回显请求里的 backend，
/// 所以结果与走注册表的调用逐字段可比。
pub fn invoke_handler(handler: &str, request: &BackendRequest) -> BackendResult {
    let backend = if request.backend.trim().is_empty() {
        "internal"
    } else {
        request.backend.as_str()
    };
    run(handler, backend, "internal", request)
}

fn provenance_of(backend: &str, backend_kind: &str, handler: &str) -> ResultProvenance {
    ResultProvenance {
        backend: backend.to_string(),
        backend_kind: backend_kind.to_string(),
        transport: OpenName::new("internal"),
        command: vec![format!("internal:{handler}")],
        ..ResultProvenance::default()
    }
}

fn run(
    handler: &str,
    backend: &str,
    backend_kind: &str,
    request: &BackendRequest,
) -> BackendResult {
    let mut provenance = provenance_of(backend, backend_kind, handler);

    let started = Instant::now();
    let output = match dispatch(handler, request) {
        Some(output) => output,
        None => {
            provenance.elapsed_ms = Some(0);
            return BackendResult::synthesized(
                request,
                BackendStatus::Error,
                format!(
                    "internal handler `{handler}` 未注册；当前已注册：{}",
                    HANDLERS.join(" / ")
                ),
                provenance,
            );
        }
    };
    provenance.elapsed_ms = Some(started.elapsed().as_millis() as u64);

    let result = BackendResult {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_RESULT.to_string(),
        identity: request.identity(),
        status: output.status,
        value: output.value,
        unit: output.unit,
        reason: output.reason,
        provenance,
        meta: Map::new(),
    };
    let violations = result.violations_against(request);
    if violations.is_empty() {
        result
    } else {
        BackendResult::synthesized(
            request,
            BackendStatus::Error,
            format!(
                "internal handler `{handler}` 产出的结果不合契约：{}",
                violations.join("；")
            ),
            result.provenance,
        )
    }
}

/// 按 handler 名分派；未注册返回 `None`。
fn dispatch(handler: &str, request: &BackendRequest) -> Option<InternalOutput> {
    match handler {
        "corpus.file" => Some(corpus_file(request)),
        _ => None,
    }
}

/// 按 uri 读取真实语料文件。
fn corpus_file(request: &BackendRequest) -> InternalOutput {
    let corpus = match &request.corpus {
        Some(corpus) => corpus,
        None => {
            return InternalOutput::error(
                "internal handler `corpus.file` 需要 request.corpus；没有语料就没有文件可读",
            )
        }
    };
    let uri = match corpus.uri.as_deref().map(str::trim) {
        Some(uri) if !uri.is_empty() => uri,
        _ => {
            return InternalOutput::error(
                "corpus 没有 uri；internal handler 按 uri 读取真实文件，不猜路径",
            )
        }
    };
    let path = Path::new(uri);
    match request.quantity.as_str() {
        "corpus.utf8_bytes" => match fs::metadata(path) {
            Ok(meta) if meta.is_file() => InternalOutput::ok(json!(meta.len()), Unit::Count),
            Ok(_) => InternalOutput::error(format!("`{uri}` 不是可读文件")),
            Err(err) => InternalOutput::error(format!("读取 `{uri}` 失败：{err}")),
        },
        "corpus.line_count" => match count_lines(path) {
            Ok(lines) => InternalOutput::ok(json!(lines), Unit::Count),
            Err(reason) => InternalOutput::error(reason),
        },
        "corpus.utf8_chars" => match count_chars(path) {
            Ok(chars) => InternalOutput::ok(json!(chars), Unit::Count),
            Err(reason) => InternalOutput::error(reason),
        },
        "corpus.distinct_lines" => match distinct_lines(path) {
            Ok(lines) => InternalOutput::ok(json!(lines), Unit::Count),
            Err(reason) => InternalOutput::error(reason),
        },
        other => InternalOutput::needs_backend(format!(
            "internal handler `corpus.file` 没有实现 quantity `{other}`；\
             已实现 corpus.utf8_bytes / corpus.line_count / corpus.utf8_chars / \
             corpus.distinct_lines"
        )),
    }
}

/// UTF-8 字符数：按 UTF-8 解码后的 Unicode scalar 数，换行符计入。
///
/// 非 UTF-8 文件报错而不是按字节猜字符数；流式读取，不整文件载入内存。
fn count_chars(path: &Path) -> Result<u64, String> {
    let file =
        fs::File::open(path).map_err(|err| format!("打开 `{}` 失败：{err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut buffer = Vec::new();
    let mut chars = 0u64;
    loop {
        let read = reader
            .read_until(b'\n', &mut buffer)
            .map_err(|err| format!("读取 `{}` 失败：{err}", path.display()))?;
        if read == 0 {
            break;
        }
        let text = std::str::from_utf8(&buffer)
            .map_err(|err| format!("`{}` 不是合法 UTF-8：{err}", path.display()))?;
        chars += text.chars().count() as u64;
        buffer.clear();
    }
    Ok(chars)
}

/// 不同行数：按 `\n` 切分、去掉行终止符后的字节串身份。
///
/// 与 [`count_lines`] 共用同一套行定义（空文件 0 行）；行内容不做 trim，
/// 回车属于行内容。流式读取，但需要保存不同行的集合。
fn distinct_lines(path: &Path) -> Result<u64, String> {
    let file =
        fs::File::open(path).map_err(|err| format!("打开 `{}` 失败：{err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut buffer = Vec::new();
    let mut lines: BTreeSet<String> = BTreeSet::new();
    loop {
        let read = reader
            .read_until(b'\n', &mut buffer)
            .map_err(|err| format!("读取 `{}` 失败：{err}", path.display()))?;
        if read == 0 {
            break;
        }
        if buffer.last() == Some(&b'\n') {
            buffer.pop();
        }
        let line = std::str::from_utf8(&buffer)
            .map_err(|err| format!("`{}` 不是合法 UTF-8：{err}", path.display()))?;
        lines.insert(line.to_string());
        buffer.clear();
    }
    Ok(lines.len() as u64)
}

/// 行数口径：`\n` 的个数，末尾没有换行符时再加 1。
///
/// 与 `python/backends/atlas_file_backend.py` 的 `count_lines` 完全一致；
/// 空文件是 0 行，不是 1 行。
fn count_lines(path: &Path) -> Result<u64, String> {
    let mut file =
        fs::File::open(path).map_err(|err| format!("打开 `{}` 失败：{err}", path.display()))?;
    let mut buffer = vec![0u8; 1 << 20];
    let mut newlines = 0u64;
    let mut last = 0u8;
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|err| format!("读取 `{}` 失败：{err}", path.display()))?;
        if read == 0 {
            break;
        }
        newlines += buffer[..read].iter().filter(|byte| **byte == b'\n').count() as u64;
        last = buffer[read - 1];
    }
    if last != 0 && last != b'\n' {
        newlines += 1;
    }
    Ok(newlines)
}

#[cfg(test)]
mod tests;
