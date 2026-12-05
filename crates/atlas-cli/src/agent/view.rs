//! Local workspace host for the native tool service, task records and resident sessions.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, OnceLock, RwLock,
};
use std::thread;
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use super::task::{runtime, Task, Tasks};
use super::telemetry::Cursor;
use super::{
    environment,
    live::LiveRuntime,
    local_host::{self, Host},
    serve::tools::{self, Service, ToolCall},
};
use crate::Fault;

mod assets;
mod gaps;
mod handcalc;
mod panels;
mod project;

#[cfg(test)]
mod tests;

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
    let panels = panels::Panels::new();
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
                        &panels,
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

mod respond;
use respond::respond;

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

/// The value of one named query parameter. A query that carries a bare token
/// keeps the form the panel declares for a single value (`/api/task?<id>`).
fn query_param(key: &str, name: &str) -> Result<Option<String>, Fault> {
    let mut bare = None;
    for pair in key.split('&').filter(|pair| !pair.is_empty()) {
        match pair.split_once('=') {
            Some((field, value)) if field == name => return decode(value).map(Some),
            Some(_) => {}
            None => bare = Some(pair),
        }
    }
    bare.map(decode).transpose()
}

/// The task a GET query names, in either the `id=<id>` or the bare `<id>` form.
fn task_by_query(tasks: &Tasks, key: &str) -> Result<Task, Fault> {
    tasks.show(&task_id(key)?)
}

/// The task id a GET query names, in either the id=<id> or the bare <id> form.
fn task_id(key: &str) -> Result<String, Fault> {
    query_param(key, "id")?
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .ok_or_else(|| Fault::Usage("缺少任务 id：请求需要 id=<任务 id>。".into()))
}

fn task_view(tasks: &Tasks, key: &str) -> Result<String, Fault> {
    task_by_query(tasks, key).and_then(|task| json(&task.view()))
}

/// The attempt number in /api/result/<n>.
fn result_number(suffix: &str) -> Result<u64, Fault> {
    let text = suffix.trim();
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Fault::Usage(
            "缺少执行编号 n：GET /api/result/<n> 需要十进制整数 <n>。".into(),
        ));
    }
    text.parse::<u64>().map_err(|_| {
        Fault::Usage("执行编号 n 超出范围：GET /api/result/<n> 的 <n> 必须是十进制整数。".into())
    })
}

/// The tool names `POST /api/tool` accepts, from the published definitions.
fn tool_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        tools::definitions()
            .into_iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_string))
            .collect()
    })
}

/// The tool call a `POST /api/tool` body carries.
///
/// The envelope's own fields are checked here, so a rejection names the field
/// that is missing or wrong instead of quoting the deserializer.
fn tool_call(body: &str) -> Result<ToolCall, Fault> {
    let value: Value = serde_json::from_str(body).map_err(|_| {
        Fault::Usage(
            "请求体不是合法 JSON：POST /api/tool 需要 {\"name\": <工具名>, \"arguments\": <JSON 对象>}。"
                .into(),
        )
    })?;
    let Value::Object(object) = value else {
        return Err(Fault::Usage(
            "请求体缺少字段 name：POST /api/tool 需要 {\"name\": <工具名>, \"arguments\": <JSON 对象>}。"
                .into(),
        ));
    };
    let name = match object.get("name") {
        None | Some(Value::Null) => {
            return Err(Fault::Usage(format!(
                "请求体缺少字段 name：POST /api/tool 需要 name（工具名）。可用的工具名：{}。",
                tool_names().join("、")
            )))
        }
        Some(Value::String(name)) => name.as_str(),
        Some(_) => return Err(Fault::Usage("字段 name 必须是字符串（工具名）。".into())),
    };
    if !tool_names().iter().any(|known| known == name) {
        return Err(Fault::Usage(format!(
            "字段 name 不是已知工具名：可用的工具名：{}。",
            tool_names().join("、")
        )));
    }
    match object.get("arguments") {
        None | Some(Value::Object(_)) => {}
        Some(_) => return Err(Fault::Usage("字段 arguments 必须是 JSON 对象。".into())),
    }
    serde_json::from_value(Value::Object(object)).map_err(|_| {
        Fault::Usage(
            "请求体不符合工具调用契约：POST /api/tool 需要 {\"name\": <工具名>, \"arguments\": <JSON 对象>}。"
                .into(),
        )
    })
}

/// The component filter of a catalog query, in either declared form.
fn catalog_filter(key: &str) -> Result<Option<String>, Fault> {
    Ok(query_param(key, "component")?.filter(|value| !value.is_empty()))
}

/// The text a browser may see for an error: a named reason and a relative
/// identifier, never a path on this machine.
fn public_error(error: &Fault, roots: &[&Path]) -> String {
    let mut text = error.to_string();
    for root in roots {
        let prefix = root.display().to_string();
        if prefix.is_empty() {
            continue;
        }
        text = text.replace(&format!("{prefix}/"), "");
        text = text.replace(&format!("{prefix}\\"), "");
        text = text.replace(&prefix, "");
    }
    text
}

/// `send_json` for GET routes: an error body never carries a local path.
fn send_json_redacted(
    request: Request,
    result: Result<String, Fault>,
    roots: &[&Path],
) -> Result<(), Fault> {
    match result {
        Ok(body) => send_json(request, Ok(body)),
        Err(error) => send(request, 400, "text/plain; charset=utf-8", public_error(&error, roots)),
    }
}

/// The POST paths this host accepts. Nothing else may be posted.
const POST_PATHS: [&str; 6] = [
    "/api/live",
    "/api/tool",
    "/api/dynamics",
    "/api/dynamics/generation",
    "/api/narration",
    "/api/host/stop-if-idle",
];

/// Whether the request's Host header is this host's own authority.
fn host_matches(headers: &[Header], authority: &str) -> bool {
    headers
        .iter()
        .any(|header| header.field.equiv("Host") && header.value.as_str() == authority)
}

/// Whether the request carries this host's local credential.
fn local_credential(headers: &[Header], authority: &str, instance: &str) -> bool {
    match headers.iter().find(|header| header.field.equiv("Origin")) {
        Some(header) => header.value.as_str() == format!("http://{authority}"),
        None => headers.iter().any(|header| {
            header.field.equiv("X-Atlas-Instance") && header.value.as_str() == instance
        }),
    }
}

/// Whether the request declares a JSON body.
fn declares_json(headers: &[Header]) -> bool {
    headers.iter().any(|header| {
        header.field.equiv("Content-Type")
            && header
                .value
                .as_str()
                .split(';')
                .next()
                .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"))
    })
}

/// The status this host answers with for a method it does not serve.
fn method_gate(method: &Method) -> Option<u16> {
    if method == &Method::Get || method == &Method::Post {
        None
    } else {
        Some(405)
    }
}

/// Whether the client asked for HTML.
fn accepts_html(accept: Option<&str>) -> bool {
    accept.is_some_and(|value| {
        value.split(',').any(|part| {
            part.split(';')
                .next()
                .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/html"))
        })
    })
}

/// The Accept header of a request.
fn accept_of(request: &Request) -> Option<String> {
    request
        .headers()
        .iter()
        .find(|header| header.field.equiv("Accept"))
        .map(|header| header.value.as_str().to_string())
}

/// The root document for scripts. Its bytes are a stable contract.
fn root_json() -> String {
    json(&json!({"application":"Atlas","interface":"local_api","desktop":"atlas workspace"}))
        .unwrap_or_default()
}

/// What a GET request maps to.
#[derive(Debug, PartialEq)]
enum GetRoute {
    Root { html: bool },
    Ui,
    Asset(&'static str),
    Panels,
    Assets,
    Gaps,
    Handcalc,
    Environment,
    Tools,
    Catalog,
    Tasks,
    Task,
    Result(String),
    NotFound,
}

/// Route one GET path.
fn route_get(path: &str, accept: Option<&str>) -> GetRoute {
    match path {
        "/" => GetRoute::Root { html: accepts_html(accept) },
        "/ui" => GetRoute::Ui,
        "/api/panels" => GetRoute::Panels,
        "/api/assets" => GetRoute::Assets,
        "/api/gaps" => GetRoute::Gaps,
        "/api/handcalc" => GetRoute::Handcalc,
        "/api/environment" => GetRoute::Environment,
        "/api/tools" => GetRoute::Tools,
        "/api/catalog" => GetRoute::Catalog,
        "/api/tasks" => GetRoute::Tasks,
        "/api/task" => GetRoute::Task,
        _ if path.starts_with("/api/result/") => {
            GetRoute::Result(path.trim_start_matches("/api/result/").to_string())
        }
        _ if path.starts_with("/assets/") => match assets::asset_path(path) {
            Some(asset) => GetRoute::Asset(asset.name),
            None => GetRoute::NotFound,
        },
        _ => GetRoute::NotFound,
    }
}
