//! 工作台 HTTP 请求分发入口。
//!
//! 2026-12-05 W156 拆分：正文逐字节搬自 view.rs（只移动，不重写；仅改 fn 可见性）。

use super::*;

pub(super) fn respond(
    mut request: Request,
    tasks: &Tasks,
    workspace: &Path,
    authority: &str,
    host: &Host,
    live: &LiveRuntime,
    panels: &panels::Panels,
    control: &Control,
    service: &mut Service<'_>,
) -> Result<(), Fault> {
    if !host_matches(request.headers(), authority) {
        return send(
            request,
            421,
            "text/plain; charset=utf-8",
            "请使用 atlas agent environment 返回的本机地址".into(),
        );
    }
    if request.method() == &Method::Post && POST_PATHS.contains(&request.url()) {
        let origin = request.headers().iter().find(|h| h.field.equiv("Origin"));
        if !local_credential(request.headers(), authority, &host.instance) {
            return send(
                request,
                403,
                "text/plain; charset=utf-8",
                "仅接受当前 Atlas 工作台的请求".into(),
            );
        }
        if !declares_json(request.headers()) {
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
            if frames.len() > crate::agent::telemetry::BATCH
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
                let sessions = live.call(crate::agent::live::LiveCall::List)?;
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
        if request.url() == "/api/tool" {
            let mut body = String::new();
            if let Err(error) = request.as_reader().read_to_string(&mut body) {
                return send(
                    request,
                    400,
                    "text/plain; charset=utf-8",
                    format!("请求体不可读：{error}"),
                );
            }
            let result = tool_call(&body)
                .and_then(|call| service.call_at(call, Some(live)))
                .and_then(|value| json(&value));
            return send_json(request, result);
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
    if let Some(status) = method_gate(request.method()) {
        return send(
            request,
            status,
            "text/plain; charset=utf-8",
            "该地址不支持此请求方法".into(),
        );
    }
    let roots = [tasks.root.as_path(), workspace];
    let (path, key) = request.url().split_once('?').unwrap_or((request.url(), ""));
    let path = path.to_string();
    let key = key.to_string();
    let accept = accept_of(&request);
    match route_get(&path, accept.as_deref()) {
        GetRoute::Root { html } => {
            if html {
                send(
                    request,
                    200,
                    assets::INDEX_CONTENT_TYPE,
                    assets::INDEX_HTML.to_string(),
                )
            } else {
                send_json_redacted(request, Ok(root_json()), &roots)
            }
        }
        GetRoute::Ui => send(
            request,
            200,
            assets::INDEX_CONTENT_TYPE,
            assets::INDEX_HTML.to_string(),
        ),
        GetRoute::Asset(name) => match assets::lookup(name) {
            Some(asset) => send(
                request,
                200,
                asset.content_type,
                String::from_utf8_lossy(asset.bytes).into_owned(),
            ),
            None => send(request, 404, "text/plain; charset=utf-8", "找不到页面".into()),
        },
        GetRoute::Panels => match panels.declaration() {
            Ok(value) => send_json_redacted(request, json(&value), &roots),
            Err(message) => send(request, 500, "text/plain; charset=utf-8", message),
        },
        // The asset manifest is the host's own listing: it is served next to
        // the panel declaration, never inside the contract-identified object.
        GetRoute::Assets => send_json_redacted(request, json(&assets::manifest()), &roots),
        GetRoute::Gaps => send_json_redacted(request, json(&gaps::collect(tasks, live)), &roots),
        GetRoute::Handcalc => {
            let store = handcalc::store();
            send_json_redacted(request, json(&handcalc::loops(store.as_ref())), &roots)
        }
        GetRoute::Environment => send_json_redacted(
            request,
            json(&environment::manifest(&tasks.root, workspace)),
            &roots,
        ),
        GetRoute::Tools => send_json_redacted(request, json(&tools::definitions()), &roots),
        GetRoute::Catalog => {
            let result = catalog_filter(&key)
                .and_then(|filter| service.catalog(None, filter.as_deref(), None))
                .and_then(|value| json(&value));
            send_json_redacted(request, result, &roots)
        }
        GetRoute::Tasks => {
            let listing = tasks
                .list()
                .and_then(|items| json(&items.iter().map(Task::summary).collect::<Vec<_>>()));
            send_json_redacted(request, listing, &roots)
        }
        GetRoute::Task => send_json_redacted(request, task_view(tasks, &key), &roots),
        GetRoute::Result(suffix) => {
            let file = (|| {
                let number = result_number(&suffix)?;
                let id = task_id(&key)?;
                let task = tasks.show(&id)?;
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
                Err(error) => {
                    // A query parameter the caller did not fill in is a bad request;
                    // a record that genuinely is not there stays 404.
                    let status = if matches!(&error, Fault::Usage(_)) { 400 } else { 404 };
                    send(
                        request,
                        status,
                        "text/plain; charset=utf-8",
                        public_error(&error, &roots),
                    )
                }
            }
        }
        GetRoute::NotFound => send(
            request,
            404,
            "text/plain; charset=utf-8",
            "找不到页面".into(),
        ),
    }
}
