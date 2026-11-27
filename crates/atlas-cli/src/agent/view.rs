//! Local workspace host for the native tool service, task records and resident sessions.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, RwLock,
};
use std::thread;
use std::time::Duration;

use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use super::task::{runtime, Task, Tasks};
use super::telemetry::Cursor;
use super::{
    environment,
    live::LiveRuntime,
    local_host::{self, Host},
    serve::tools::{self, Service},
};
use crate::Fault;

#[derive(Default)]
struct Control {
    desktop_owned: bool,
    stopping: AtomicBool,
    operations: RwLock<()>,
    observers: Arc<AtomicUsize>,
    closing_lease: Mutex<Option<File>>,
}

struct Observer(Arc<AtomicUsize>);

impl Drop for Observer {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

pub(super) fn serve(
    tasks: &Tasks,
    workspace: &Path,
    port: u16,
    desktop_owned: bool,
) -> Result<(), Fault> {
    if let Some(url) = local_host::address(&tasks.root) {
        if port != 0 && url != format!("http://127.0.0.1:{port}") {
            return Err(Fault::Usage(format!("该任务根的工作台已在 {url} 运行")));
        }
        println!("{url}");
        return Ok(());
    }
    let server = Server::http(("127.0.0.1", port)).map_err(runtime)?;
    let addr = server
        .server_addr()
        .to_ip()
        .ok_or_else(|| Fault::Runtime("工作台没有本机 TCP 地址".into()))?;
    let authority = addr.to_string();
    let host = Host::register(&tasks.root, addr.port())?;
    let live = LiveRuntime::recorded(&tasks.root)?;
    let control = Control {
        desktop_owned,
        ..Default::default()
    };
    println!("http://{authority}");
    io::stdout().flush().map_err(runtime)?;
    // A slow model forward may occupy one handler; task inspection remains available.
    let workers = thread::available_parallelism()
        .map_or(2, usize::from)
        .clamp(2, 8);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut service = Service::new(tasks, workspace);
                while !control.stopping.load(Ordering::Acquire) {
                    let request = match server.recv_timeout(Duration::from_millis(300)) {
                        Ok(Some(request)) => request,
                        Ok(None) => continue,
                        Err(_) => break,
                    };
                    if let Err(error) = respond(
                        request,
                        tasks,
                        workspace,
                        &authority,
                        &host,
                        &live,
                        &control,
                        &mut service,
                    ) {
                        eprintln!("{error}");
                    }
                }
            });
        }
    });
    // Publish the absence of a host before letting a new window acquire its viewer lease.
    drop(host);
    drop(control);
    Ok(())
}

fn respond(
    mut request: Request,
    tasks: &Tasks,
    workspace: &Path,
    authority: &str,
    host: &Host,
    live: &LiveRuntime,
    control: &Control,
    service: &mut Service<'_>,
) -> Result<(), Fault> {
    if !request
        .headers()
        .iter()
        .any(|header| header.field.equiv("Host") && header.value.as_str() == authority)
    {
        return send(
            request,
            421,
            "text/plain; charset=utf-8",
            "请使用 atlas agent environment 返回的本机地址".into(),
        );
    }
    if request.method() == &Method::Post
        && matches!(
            request.url(),
            "/api/live"
                | "/api/tool"
                | "/api/dynamics"
                | "/api/dynamics/generation"
                | "/api/narration"
                | "/api/host/stop-if-idle"
        )
    {
        let origin = request.headers().iter().find(|h| h.field.equiv("Origin"));
        let local = match origin {
            Some(header) => header.value.as_str() == format!("http://{authority}"),
            None => request
                .headers()
                .iter()
                .any(|h| h.field.equiv("X-Atlas-Instance") && h.value.as_str() == host.instance),
        };
        if !local {
            return send(
                request,
                403,
                "text/plain; charset=utf-8",
                "仅接受当前 Atlas 工作台的请求".into(),
            );
        }
        let json_type = request.headers().iter().any(|h| {
            h.field.equiv("Content-Type")
                && h.value
                    .as_str()
                    .split(';')
                    .next()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"))
        });
        if !json_type {
            return send(
                request,
                415,
                "text/plain; charset=utf-8",
                "请求需要 application/json".into(),
            );
        }
        if request.url() == "/api/dynamics/generation" {
            if origin.is_some() {
                return send(
                    request,
                    403,
                    "text/plain; charset=utf-8",
                    "提交生成读数需要本机宿主凭据".into(),
                );
            }
            let frames: Vec<atlas_core::dynamics::DynamicsFrame> =
                match serde_json::from_reader(request.as_reader()) {
                    Ok(frames) => frames,
                    Err(err) => {
                        return send(request, 400, "text/plain; charset=utf-8", err.to_string())
                    }
                };
            if frames.len() > super::telemetry::BATCH
                || frames.iter().any(|frame| {
                    frame.source != "worker.generate"
                        || frame.model.is_empty()
                        || !frame.session.starts_with("generate-")
                        || !matches!(frame.action.as_str(), "step" | "close")
                        || frame.action == "step" && frame.token.is_none()
                })
            {
                return send(
                    request,
                    400,
                    "text/plain; charset=utf-8",
                    "无效的生成读数".into(),
                );
            }
            for mut frame in frames {
                // Generation frames may not smuggle a narration card past the
                // evidence gate; only /api/narration can set one.
                frame.narration = None;
                live.feed.push(frame);
            }
            return send_json(request, json(&json!({"received":true})));
        }
        if request.url() == "/api/narration" {
            if origin.is_some() {
                return send(
                    request,
                    403,
                    "text/plain; charset=utf-8",
                    "叙述提交只接受本机 Agent 凭据".into(),
                );
            }
            let submission: atlas_core::dynamics::NarrationSubmission =
                match serde_json::from_reader(request.as_reader()) {
                    Ok(value) => value,
                    Err(err) => {
                        return send(request, 400, "text/plain; charset=utf-8", err.to_string())
                    }
                };
            let mut card = submission.narration;
            if let Err(errors) = card.validate() {
                return send(
                    request,
                    400,
                    "text/plain; charset=utf-8",
                    errors.join("；"),
                );
            }
            card.verified = false;
            card.verification = None;
            match submission.evidence.as_deref() {
                Some(path) => {
                    let bytes = match std::fs::read(path) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            return send(
                                request,
                                400,
                                "text/plain; charset=utf-8",
                                format!("读证据 {path} 失败：{error}"),
                            )
                        }
                    };
                    let digest = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
                    if digest != card.evidence_digest.as_str() {
                        return send(
                            request,
                            422,
                            "text/plain; charset=utf-8",
                            format!(
                                "证据摘要不一致：卡片 {}，文件 {digest}",
                                card.evidence_digest.as_str()
                            ),
                        );
                    }
                    card.verified = true;
                    card.verification = Some(format!("sha256 matched {path}"));
                }
                None => {
                    card.verification = Some("未提供证据文件；卡片保持未验证".into());
                }
            }
            let verified = card.verified;
            live.feed.push(atlas_core::dynamics::DynamicsFrame {
                action: "narration".into(),
                source: "agent.narration".into(),
                session: card
                    .conditions
                    .get("session")
                    .cloned()
                    .unwrap_or_default(),
                model: card.conditions.get("model").cloned().unwrap_or_default(),
                narration: Some(card),
                ..Default::default()
            });
            return send_json(request, json(&json!({"received": true, "verified": verified})));
        }
        if request.url() == "/api/dynamics" {
            let cursor: Cursor = match serde_json::from_reader(request.as_reader()) {
                Ok(cursor) => cursor,
                Err(err) => {
                    return send(request, 400, "text/plain; charset=utf-8", err.to_string())
                }
            };
            if cursor.wait_ms == 0 {
                return send_json(request, json(&live.feed.read(&cursor)));
            }
            // Long-poll observers must never consume the threads which run model actions.
            const MAX_WAITERS: usize = 8;
            let observer = Observer(Arc::clone(&control.observers));
            if observer.0.fetch_add(1, Ordering::AcqRel) >= MAX_WAITERS {
                return send(
                    request,
                    429,
                    "text/plain; charset=utf-8",
                    "已有多个监听器在等候新事件".into(),
                );
            }
            let feed = Arc::clone(&live.feed);
            thread::Builder::new()
                .name("atlas-dynamics-reader".into())
                .spawn(move || {
                    let _observer = observer;
                    let value = feed.read(&cursor);
                    let _ = send_json(request, json(&value));
                })
                .map_err(runtime)?;
            return Ok(());
        }
        if request.url() == "/api/host/stop-if-idle" {
            if origin.is_some() {
                return send(
                    request,
                    403,
                    "text/plain; charset=utf-8",
                    "此操作需要本机宿主凭据".into(),
                );
            }
            let reason: serde_json::Value = match serde_json::from_reader(request.as_reader()) {
                Ok(value) => value,
                Err(err) => {
                    return send(request, 400, "text/plain; charset=utf-8", err.to_string())
                }
            };
            if reason["viewer_closed"] == true && !control.desktop_owned {
                return send_json(request, json(&json!({"stopped":false})));
            }
            let stopped = if let (Some(lease), Ok(_exclusive)) = (
                local_host::no_viewers(&tasks.root)?,
                control.operations.try_write(),
            ) {
                let sessions = live.call(super::live::LiveCall::List)?;
                let idle = sessions["sessions"].as_array().is_some_and(Vec::is_empty)
                    && tasks.list()?.iter().all(|task| task.status() != "running");
                if idle {
                    *control.closing_lease.lock().map_err(runtime)? = Some(lease);
                    control.stopping.store(true, Ordering::Release);
                }
                idle
            } else {
                false
            };
            return send_json(request, json(&json!({"stopped":stopped})));
        }
        let _operation = control.operations.read().map_err(runtime)?;
        if control.stopping.load(Ordering::Acquire) {
            return send(
                request,
                503,
                "text/plain; charset=utf-8",
                "宿主正在关闭".into(),
            );
        }
        let result = if request.url() == "/api/live" {
            serde_json::from_reader(request.as_reader())
                .map_err(runtime)
                .and_then(|call| live.call(call))
        } else {
            serde_json::from_reader(request.as_reader())
                .map_err(runtime)
                .and_then(|call| service.call_at(call, Some(live)))
        };
        return send_json(request, result.and_then(|value| json(&value)));
    }
    if request.method() != &Method::Get {
        return send(
            request,
            405,
            "text/plain; charset=utf-8",
            "该地址不支持此请求方法".into(),
        );
    }
    let (path, key) = request.url().split_once('?').unwrap_or((request.url(), ""));
    match path {
        "/" => send_json(
            request,
            json(
                &json!({"application":"Atlas","interface":"local_api","desktop":"atlas workspace"}),
            ),
        ),
        "/api/environment" => send_json(
            request,
            json(&environment::manifest(&tasks.root, workspace)),
        ),
        "/api/tools" => send_json(request, json(&tools::definitions())),
        "/api/catalog" => {
            let result = decode(key)
                .and_then(|component| {
                    let filter = (!component.is_empty()).then_some(component.as_str());
                    service.catalog(None, filter, None)
                })
                .and_then(|value| json(&value));
            send_json(request, result)
        }
        "/api/tasks" => {
            let listing = tasks
                .list()
                .and_then(|items| json(&items.iter().map(Task::summary).collect::<Vec<_>>()));
            send_json(request, listing)
        }
        "/api/task" => {
            let item = decode(key)
                .and_then(|id| tasks.show(&id))
                .and_then(|task| json(&task.view()));
            send_json(request, item)
        }
        _ if path.starts_with("/api/result/") => {
            let number = path.trim_start_matches("/api/result/").parse::<u64>();
            let file = (|| {
                let number = number.map_err(runtime)?;
                let task = tasks.show(&decode(key)?)?;
                let attempt = task
                    .steps
                    .iter()
                    .flat_map(|step| &step.attempts)
                    .find(|attempt| attempt.number == number)
                    .ok_or_else(|| Fault::Runtime(format!("找不到执行记录 #{number}")))?;
                File::open(&attempt.artifact).map_err(runtime)
            })();
            match file {
                Ok(file) => request
                    .respond(
                        Response::from_file(file)
                            .with_header(header("Content-Type", "text/plain; charset=utf-8"))
                            .with_header(header("X-Content-Type-Options", "nosniff"))
                            .with_header(header("Cache-Control", "no-store")),
                    )
                    .map_err(runtime),
                Err(error) => send(request, 404, "text/plain; charset=utf-8", error.to_string()),
            }
        }
        _ => send(
            request,
            404,
            "text/plain; charset=utf-8",
            "找不到页面".into(),
        ),
    }
}

fn send_json(request: Request, result: Result<String, Fault>) -> Result<(), Fault> {
    match result {
        Ok(body) => send(request, 200, "application/json; charset=utf-8", body),
        Err(error) => send(request, 400, "text/plain; charset=utf-8", error.to_string()),
    }
}

fn json(value: &impl Serialize) -> Result<String, Fault> {
    serde_json::to_string(value).map_err(runtime)
}

fn send(request: Request, status: u16, content_type: &str, body: String) -> Result<(), Fault> {
    request
        .respond(
            Response::from_string(body)
                .with_status_code(StatusCode(status))
                .with_header(header("Content-Type", content_type))
                .with_header(header("X-Content-Type-Options", "nosniff"))
                .with_header(header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"))
                .with_header(header("Cache-Control", "no-store")),
        )
        .map_err(runtime)
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("fixed response header")
}

fn decode(input: &str) -> Result<String, Fault> {
    let mut input = input.as_bytes();
    let mut bytes = Vec::new();
    while let Some((&first, rest)) = input.split_first() {
        if first == b'%' {
            let code = rest
                .get(..2)
                .ok_or_else(|| Fault::Usage("任务 id 编码不完整".into()))?;
            let mut byte = [0];
            hex::decode_to_slice(code, &mut byte).map_err(runtime)?;
            bytes.push(byte[0]);
            input = &rest[2..];
        } else {
            bytes.push(first);
            input = rest;
        }
    }
    String::from_utf8(bytes).map_err(runtime)
}
