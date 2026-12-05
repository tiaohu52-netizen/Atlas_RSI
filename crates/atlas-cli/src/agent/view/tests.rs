//! Tests for the web surface of the local workspace host.

use super::*;
use atlas_handcalc::HandcalcStore;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::thread;
use tiny_http::{Header, Method, Server};

fn temp_root(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "atlas-web-view-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).expect("create temp root");
    path
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("header")
}

/// 8. The root answers HTML to a browser and keeps its JSON body for scripts.
#[test]
fn the_root_answers_html_only_to_a_browser_and_keeps_its_json_body() {
    assert!(accepts_html(Some("text/html")));
    assert!(accepts_html(Some("text/html,application/xhtml+xml")));
    assert!(accepts_html(Some("text/html; charset=utf-8")));
    assert!(!accepts_html(Some("application/json")));
    assert!(!accepts_html(Some("*/*")));
    assert!(!accepts_html(None));
    assert_eq!(
        root_json(),
        r#"{"application":"Atlas","desktop":"atlas workspace","interface":"local_api"}"#
    );
}

/// 9. Only the names in the manifest are served; nothing else is looked up.
#[test]
fn assets_outside_the_manifest_are_refused() {
    for path in [
        "/assets/../secret",
        "/assets/%2e%2e/secret",
        "/assets/a/b",
        "/assets/",
    ] {
        assert!(assets::asset_path(path).is_none(), "{path} 必须拒绝");
    }
    for name in [
        "../secret",
        "%2e%2e/secret",
        "a/b",
        "",
        "..",
        ".",
        "\\secret",
        "app.js/",
    ] {
        assert!(assets::lookup(name).is_none(), "{name} 必须拒绝");
    }
    assert!(assets::asset_path("/assets/app.js").is_some());
    assert!(assets::asset_path("/assets/app.css").is_some());
    assert!(assets::asset_path("/assets/index.html").is_some());
}

/// Serve the host's own GET routing for the duration of one test.
fn test_server() -> u16 {
    let server = Server::http(("127.0.0.1", 0)).expect("server");
    let port = server
        .server_addr()
        .to_ip()
        .expect("address")
        .port();
    thread::spawn(move || {
        for request in server.incoming_requests() {
            let accept = request
                .headers()
                .iter()
                .find(|header| header.field.equiv("Accept"))
                .map(|header| header.value.as_str().to_string());
            let path = request.url().to_string();
            match route_get(&path, accept.as_deref()) {
                GetRoute::Root { html } => {
                    if html {
                        let _ = send(
                            request,
                            200,
                            assets::INDEX_CONTENT_TYPE,
                            assets::INDEX_HTML.to_string(),
                        );
                    } else {
                        let _ = send_json(request, Ok(root_json()));
                    }
                }
                GetRoute::Ui => {
                    let _ = send(
                        request,
                        200,
                        assets::INDEX_CONTENT_TYPE,
                        assets::INDEX_HTML.to_string(),
                    );
                }
                GetRoute::Asset(name) => match assets::lookup(name) {
                    Some(asset) => {
                        let _ = send(
                            request,
                            200,
                            asset.content_type,
                            String::from_utf8_lossy(asset.bytes).into_owned(),
                        );
                    }
                    None => {
                        let _ = send(request, 404, "text/plain; charset=utf-8", "找不到页面".into());
                    }
                },
                _ => {
                    let _ = send(request, 404, "text/plain; charset=utf-8", "找不到页面".into());
                }
            }
        }
    });
    port
}

fn request(port: u16, raw: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.write_all(raw.as_bytes()).expect("write request");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read response");
    response
}

/// 10. An asset is served with the house headers.
#[test]
fn an_asset_is_served_with_the_house_headers() {
    let port = test_server();
    let response = request(
        port,
        &format!("GET /assets/app.js HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    assert!(
        response.contains("Content-Type: text/javascript; charset=utf-8"),
        "{response}"
    );
    assert!(response.contains("X-Content-Type-Options: nosniff"), "{response}");
    assert!(response.contains("Content-Security-Policy:"), "{response}");
    assert!(response.contains("Cache-Control: no-store"), "{response}");
}

/// 9 (over HTTP). A path outside the manifest is not found.
#[test]
fn a_path_outside_the_manifest_is_not_found() {
    let port = test_server();
    for path in [
        "/assets/../secret",
        "/assets/%2e%2e/secret",
        "/assets/a/b",
        "/assets/",
    ] {
        let response = request(
            port,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
        );
        assert!(response.starts_with("HTTP/1.1 404"), "{path} 必须 404：{response}");
    }
}

/// 11. The manifest carries the digest of the embedded bytes.
#[test]
fn the_asset_manifest_carries_the_digest_of_the_embedded_bytes() {
    let manifest = assets::manifest();
    assert!(!manifest.is_empty(), "资产清单不能为空");
    for entry in &manifest {
        let name = entry["name"].as_str().expect("name");
        let asset = assets::lookup(name).expect("manifest entry must resolve");
        assert_eq!(entry["bytes"].as_u64(), Some(asset.bytes.len() as u64));
        assert_eq!(
            entry["sha256"].as_str(),
            Some(assets::digest_hex(asset.bytes).as_str())
        );
        assert_eq!(entry["sha256"].as_str().map(str::len), Some(64));
        assert!(entry["content_type"].as_str().is_some());
    }
    let names: Vec<&str> = manifest
        .iter()
        .filter_map(|entry| entry["name"].as_str())
        .collect();
    for expected in ["index.html", "app.js", "app.css"] {
        assert!(names.contains(&expected), "清单必须列出 {expected}");
    }
}

/// 12. A missing field becomes null plus one gap row, never 0.
#[test]
fn a_missing_field_becomes_null_and_a_gap_row() {
    let payload = json!({"id": "demo", "status": "ok"});
    let (fields, gaps) = project::project_fields(
        &payload,
        "task",
        "任务 demo",
        &[("id", "id", "L1"), ("budget", "budget", "unknown")],
    );
    let missing = fields
        .iter()
        .find(|field| field.name == "budget")
        .expect("projected field");
    assert!(missing.value.is_none(), "缺失字段必须是 null，不是 0");
    assert_eq!(serde_json::to_value(&missing.value).unwrap(), Value::Null);
    assert_eq!(gaps.len(), 1, "缺失字段必须产生一条 gap 行");
    assert_eq!(gaps[0].source, "task");
    assert_eq!(gaps[0].status, "missing");
    assert!(gaps[0].next_edge.is_some() || gaps[0].route.is_some());
    let rendered = serde_json::to_string(&fields).unwrap();
    assert!(
        !rendered.contains("\"value\":0"),
        "缺失字段不得渲染成 0：{rendered}"
    );
}

/// 13. Nothing to report means no gap rows at all.
#[test]
fn there_are_no_gap_rows_when_there_is_nothing_to_report() {
    let root = temp_root("gaps-empty");
    let tasks = Tasks {
        root: root.clone(),
    };
    let live = LiveRuntime::new();
    let store = HandcalcStore::at(root.join("handcalc"));
    let rows = gaps::collect_with(&tasks, &live, Some(&store));
    assert!(
        rows.is_empty(),
        "空任务根与没有 loop 时不应有 gap 行：{rows:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// 14. A broken source becomes a host error row, not a failed response.
#[test]
fn a_broken_source_becomes_a_host_error_row() {
    let root = temp_root("gaps-broken");
    let broken = root.join("tasks").join("broken");
    std::fs::create_dir_all(&broken).expect("create task dir");
    std::fs::write(broken.join("task.json"), "{ this is not json").expect("write");
    let tasks = Tasks {
        root: root.clone(),
    };
    let live = LiveRuntime::new();
    let store = HandcalcStore::at(root.join("handcalc"));
    let rows = gaps::collect_with(&tasks, &live, Some(&store));
    assert!(
        rows.iter()
            .any(|row| row.source == "host" && row.status == "error"),
        "损坏的来源必须变成 source=host,status=error 的 gap 行：{rows:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// 15. The gates that were already there still reject the same requests.
#[test]
fn the_existing_gates_still_reject_the_same_requests() {
    // 421: the Host header must be this host's own authority.
    assert!(!host_matches(&[header("Host", "example.com")], "127.0.0.1:18878"));
    assert!(host_matches(
        &[header("Host", "127.0.0.1:18878")],
        "127.0.0.1:18878"
    ));
    // 403: a POST needs this host's credential.
    assert!(!local_credential(
        &[],
        "127.0.0.1:18878",
        "instance-1"
    ));
    assert!(!local_credential(
        &[header("Origin", "http://elsewhere")],
        "127.0.0.1:18878",
        "instance-1"
    ));
    assert!(local_credential(
        &[header("Origin", "http://127.0.0.1:18878")],
        "127.0.0.1:18878",
        "instance-1"
    ));
    assert!(local_credential(
        &[header("X-Atlas-Instance", "instance-1")],
        "127.0.0.1:18878",
        "instance-1"
    ));
    assert!(!local_credential(
        &[header("X-Atlas-Instance", "other")],
        "127.0.0.1:18878",
        "instance-1"
    ));
    // 415: the body must be JSON.
    assert!(!declares_json(&[header("Content-Type", "text/plain")]));
    assert!(declares_json(&[header("Content-Type", "application/json")]));
    assert!(declares_json(&[
        header("Content-Type", "application/json; charset=utf-8")
    ]));
    // 405: every other method.
    assert_eq!(method_gate(&Method::Put), Some(405));
    assert_eq!(method_gate(&Method::Delete), Some(405));
    assert_eq!(method_gate(&Method::Get), None);
    assert_eq!(method_gate(&Method::Post), None);
    // The controlled POST paths did not change.
    assert_eq!(POST_PATHS.len(), 6);
    for path in [
        "/api/live",
        "/api/tool",
        "/api/dynamics",
        "/api/dynamics/generation",
        "/api/narration",
        "/api/host/stop-if-idle",
    ] {
        assert!(POST_PATHS.contains(&path), "{path} 必须仍是受控 POST 路径");
    }
}

/// 16. The declared `?id=` form reads the same task as the bare form.
#[test]
fn a_task_query_reads_both_the_named_and_the_bare_form() {
    let root = temp_root("task-query");
    let tasks = Tasks { root: root.clone() };
    let id = "explore-1";
    let dir = tasks.dir(id);
    std::fs::create_dir_all(&dir).expect("create task dir");
    let task = Task {
        schema: "atlas.agent_task/1".into(),
        id: id.into(),
        goal: "验证任务查询".into(),
        workspace: root.clone(),
        store: root.join("store"),
        compositions: None,
        math_methods: None,
        budget: 1,
        used: 0,
        paused: false,
        auto_promote: false,
        hooks: Vec::new(),
        hook_events_count: 0,
        evolution: None,
        steps: Vec::new(),
    };
    std::fs::write(dir.join("task.json"), serde_json::to_string(&task).expect("serialize"))
        .expect("write task");

    let named = task_view(&tasks, &format!("id={id}")).expect("named form");
    let bare = task_view(&tasks, id).expect("bare form");
    assert_eq!(named, bare, "两种 query 形式必须读到同一条任务记录");
    let parsed: Value = serde_json::from_str(&named).expect("json");
    assert_eq!(parsed["id"].as_str(), Some(id));
    assert_eq!(parsed["steps"].as_array().map(Vec::len), Some(0));

    let missing = task_by_query(&tasks, "").err().expect("缺少任务 id 必须报错");
    assert!(!missing.to_string().contains(&root.display().to_string()), "{missing}");
    let _ = std::fs::remove_dir_all(&root);
}

/// 17. The catalog filter reads the declared `?component=` form and the bare token.
#[test]
fn a_catalog_query_reads_both_the_named_and_the_bare_form() {
    assert_eq!(catalog_filter("component=web").expect("named"), Some("web".into()));
    assert_eq!(catalog_filter("web").expect("bare"), Some("web".into()));
    assert_eq!(catalog_filter("").expect("empty"), None);
    assert_eq!(catalog_filter("component=").expect("empty value"), None);
    assert_eq!(catalog_filter("component=web&after=0").expect("extra"), Some("web".into()));
    assert_eq!(catalog_filter("after=0").expect("absent"), None);
}

/// 18. A query parameter is named, decoded, and never swallows the whole query.
#[test]
fn a_query_parameter_is_named_and_percent_decoded() {
    assert_eq!(query_param("id=explore-1", "id").expect("named"), Some("explore-1".into()));
    assert_eq!(query_param("explore-1", "id").expect("bare"), Some("explore-1".into()));
    assert_eq!(query_param("id=a%2Db", "id").expect("escaped"), Some("a-b".into()));
    assert_eq!(query_param("after=0&id=explore-1", "id").expect("ordered"), Some("explore-1".into()));
    assert_eq!(query_param("after=0", "id").expect("absent"), None);
    assert_eq!(query_param("", "id").expect("empty"), None);
}

/// 19. An error body keeps the relative identifier and drops the local path.
#[test]
fn an_error_body_keeps_the_relative_identifier_and_drops_the_local_path() {
    let root = temp_root("redact");
    let path = root.join("tasks").join("x").join("task.json");
    let error = Fault::Runtime(format!("读 {} 失败：No such file or directory", path.display()));
    let text = public_error(&error, &[root.as_path()]);
    assert!(!text.contains(&root.display().to_string()), "{text}");
    assert!(text.contains("tasks/x/task.json"), "{text}");
    assert_eq!(public_error(&Fault::Runtime(root.display().to_string()), &[root.as_path()]), "");
    let _ = std::fs::remove_dir_all(&root);
}

/// Whether the text carries a run of len hexadecimal digits: a digest.
fn has_hex_run(text: &str, len: usize) -> bool {
    let mut run = 0usize;
    for byte in text.bytes() {
        if byte.is_ascii_hexdigit() {
            run += 1;
            if run >= len {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// 20. 空 id 是缺失的参数：正文点名 id，不出现哈希路径。
#[test]
fn an_empty_task_id_is_a_missing_parameter_not_a_hashed_path() {
    let root = temp_root("task-id-empty");
    let tasks = Tasks { root: root.clone() };
    for key in ["id=", "id=%20%20", ""] {
        let error = task_by_query(&tasks, key)
            .err()
            .unwrap_or_else(|| panic!("{key} 必须被拒绝"));
        let text = public_error(&error, &[root.as_path()]);
        assert!(text.contains("id"), "{key} 的正文必须点名 id：{text}");
        assert!(
            !text.contains("task.json"),
            "{key} 的正文不得出现内部记录路径：{text}"
        );
        assert!(!has_hex_run(&text, 40), "{key} 的正文不得出现内部哈希：{text}");
        assert!(
            !text.contains(&root.display().to_string()),
            "{key} 的正文不得出现本机路径：{text}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}
/// 21. 合法但不存在的 id 保留相对记录路径措辞。
#[test]
fn a_valid_but_absent_task_id_keeps_the_relative_record_path() {
    let root = temp_root("task-id-absent");
    let tasks = Tasks { root: root.clone() };
    let error = task_by_query(&tasks, "id=no-such-task")
        .err()
        .expect("不存在的任务必须报错");
    let text = public_error(&error, &[root.as_path()]);
    assert!(text.contains("task.json"), "{text}");
    assert!(!text.contains(&root.display().to_string()), "{text}");
    assert!(!text.starts_with('/'), "{text}");
    let _ = std::fs::remove_dir_all(&root);
}
/// 22. /api/result/<n> 的编号必须是十进制整数：正文不交出去解析器措辞。
#[test]
fn a_result_number_that_is_not_a_number_names_the_parameter() {
    for suffix in ["<n>", "", "1.5", "-1", "abc", "1/2"] {
        let error = result_number(suffix)
            .err()
            .unwrap_or_else(|| panic!("{suffix} 必须被拒绝"));
        let text = error.to_string();
        assert!(text.contains('n'), "{suffix} 的正文必须点名 n：{text}");
        assert!(!text.contains("invalid digit found in string"), "{text}");
        assert!(!text.contains("ParseIntError"), "{text}");
    }
    assert_eq!(result_number("1").ok(), Some(1));
}

/// 23. 结果取址同样要求任务 id：空 id 点名 id，不出现哈希路径。
#[test]
fn a_result_for_an_empty_task_id_names_the_parameter() {
    let root = temp_root("result-id-empty");
    let error = task_id("id=").err().expect("空 id 必须被拒绝");
    let text = public_error(&error, &[root.as_path()]);
    assert!(text.contains("id"), "{text}");
    assert!(!text.contains("task.json"), "{text}");
    assert!(!has_hex_run(&text, 40), "{text}");
    assert!(!text.contains(&root.display().to_string()), "{text}");
    let _ = std::fs::remove_dir_all(&root);
}
/// 24. POST /api/tool 的请求体被拒时点名字段，不把解析器措辞交出去。
#[test]
fn a_tool_body_without_a_name_names_the_field() {
    for body in [
        "",
        "{}",
        "[]",
        "{\"arguments\":{}}",
        "{\"name\":5}",
        "{\"name\":\"not_a_tool\"}",
    ] {
        let error = tool_call(body)
            .err()
            .unwrap_or_else(|| panic!("{body} 必须被拒绝"));
        let text = error.to_string();
        assert!(text.contains("name"), "{body} 的正文必须点名 name：{text}");
        assert!(!text.contains('\u{60}'), "{body}：{text}");
        assert!(!text.contains("at line"), "{body}：{text}");
        assert!(!text.contains("column"), "{body}：{text}");
        assert!(!text.contains("invalid type"), "{body}：{text}");
        assert!(!text.contains("unknown variant"), "{body}：{text}");
    }
    assert!(tool_call("{\"name\":\"atlas_guide\",\"arguments\":{}}").is_ok());
    assert!(tool_call("{\"name\":\"atlas_doctor\"}").is_ok());
}

/// 25. 模板来源不得被字面取址：UI 先按声明筛出带参数的来源。
#[test]
fn the_page_does_not_fetch_template_sources_literally() {
    assert!(
        assets::APP_JS.contains("isTemplateSource"),
        "UI 必须区分模板来源与可直接取址的来源"
    );
    assert!(
        !assets::APP_JS.contains("sources.map(fetchJson)"),
        "UI 不得对每一条来源无差别 fetch"
    );
    assert!(
        assets::APP_JS.contains("逐条目来源"),
        "面板必须说明逐条目数据来自哪里"
    );
}