//! `atlas backend`：外部后端协议的入口。
//!
//! 这里**不内置任何后端**：manifest 描述谁能算什么，Atlas 负责装载、
//! 解析、调用与校验。Python / HF / torch / 远端服务都通过同一套
//! `atlas.backend/1` 声明进入，控制面里没有「默认后端」。
//!
//! 退出码：
//! - `resolve` 总是 0（选择结果本身就是答案；看 `ok` 字段）；
//! - `run` 产出 `ok` / `missing` / `needs_backend` 时 0，产出 `error` 时 1；
//! - 参数用法错 2。

use std::fs;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::time::Duration;

use atlas_backend::{
    register_manifest, BackendEntry, BackendError, BackendManifest, BackendRegistry, BackendRequest,
    BackendResult, BackendSelection, BackendStatus, ResultProvenance, SCHEMA_BACKEND,
    SCHEMA_BACKEND_REQUEST, SCHEMA_BACKEND_RESULT, SCHEMA_BACKEND_SELECTION,
};
use serde_json::{json, Value};

use crate::{Args, Fault};

/// 子命令用法。
const USAGE: &str = "\
atlas backend —— 外部后端协议（atlas.backend/1）
用法：
  atlas backend list [--dir <目录>] [--json]
        列出已注册后端及其 capability
  atlas backend check <产物.json> [--json]
        语义校验 backend / backend_request / backend_result / backend_selection
  atlas backend register <manifest.json>… --dir <目录> [--force]
        校验并写入注册目录；同名内容不同必须显式 --force
  atlas backend resolve [--dir <目录>] --request <文件|内联JSON> [--backend <id>] [--json]
        解析请求能落到哪些后端；不能接的给出逐条原因
  atlas backend run [--dir <目录>] --request <文件|内联JSON> [--backend <id>] [--timeout-ms N] [--out <结果.json>]
        调用选中的后端，产出 atlas.backend_result/1
  --dir 或 ATLAS_BACKENDS 优先。读取时默认使用所选 Atlas 运行时的 backends。注册写入需要指定目录。

退出码：0 成功 / 1 运行失败 / 2 用法错
";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "list" => list(&argv[1..]),
        "check" => check(&argv[1..]),
        "register" => register(&argv[1..]),
        "resolve" => resolve(&argv[1..]),
        "run" => run_one(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 backend 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn explicit_registry_dir(dir: Option<&str>) -> Result<Option<PathBuf>, Fault> {
    if let Some(dir) = dir {
        if dir.trim().is_empty() {
            return Err(Fault::Usage(
                "--dir 是空字符串；后端注册目录必须显式给出".to_string(),
            ));
        }
        return Ok(Some(PathBuf::from(dir)));
    }
    if let Ok(dir) = std::env::var("ATLAS_BACKENDS") {
        if !dir.trim().is_empty() {
            return Ok(Some(PathBuf::from(dir)));
        }
    }
    Ok(None)
}

pub(crate) fn read_registry_dir(dir: Option<&str>) -> Result<Option<PathBuf>, Fault> {
    if let Some(path) = explicit_registry_dir(dir)? {
        return Ok(Some(path));
    }
    Ok(crate::worker::runtime_root().ok().and_then(|runtime| {
        let path = runtime.path.join("backends");
        (path.is_dir() || runtime.source == crate::worker::RuntimeSource::Packaged).then_some(path)
    }))
}

pub(crate) fn registry_dir(args: &Args) -> Result<PathBuf, Fault> {
    read_registry_dir(args.flag("dir"))?.ok_or_else(|| Fault::Usage(
        "找不到随 Atlas 提供的后端声明。请提供 --dir 或 ATLAS_BACKENDS".into(),
    ))
}

pub(crate) fn load_registry(dir: &Path) -> Result<BackendRegistry, Fault> {
    BackendRegistry::load_dir(dir).map_err(|err| Fault::Runtime(backend_error(&err)))
}

/// Resolve the interpreter at execution time. A bundled Worker lives beside its
/// manifest registry in the selected runtime, while input paths belong to the caller.
pub(crate) fn execution_entry(entry: &BackendEntry) -> Result<Cow<'_, BackendEntry>, Fault> {
    let transport = &entry.manifest.transport;
    if transport.command.first().map(String::as_str) != Some("$ATLAS_PYTHON") {
        return Ok(Cow::Borrowed(entry));
    }
    let mut bound = entry.clone();
    let command = &mut bound.manifest.transport.command;
    command[0] = crate::worker::python_command(None);
    if command.get(1).map(String::as_str) == Some("python/atlas_worker.py") && transport.cwd.is_none() {
        let registry = Path::new(&entry.source).parent().and_then(|dir| dir.canonicalize().ok());
        let bundled = crate::worker::runtime_root().ok()
            .and_then(|runtime| runtime.path.join("backends").canonicalize().ok());
        if registry.is_some() && registry == bundled {
            command[1] = crate::worker::locate_worker(None)?.to_string_lossy().into_owned();
            // The callback path must survive this process; see worker::atlas_callback_binary.
            let executable = crate::worker::atlas_callback_binary()
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            bound.manifest.transport.env.insert("ATLAS_BIN".into(), executable.to_string_lossy().into_owned());
            bound.manifest.transport.env.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
        }
    }
    Ok(Cow::Owned(bound))
}

fn backend_error(err: &BackendError) -> String {
    err.to_string()
}

fn read_value(path: &str, what: &str) -> Result<Value, Fault> {
    let text = fs::read_to_string(path)
        .map_err(|err| Fault::Runtime(format!("读取{what} {path} 失败：{err}")))?;
    serde_json::from_str(&text)
        .map_err(|err| Fault::Runtime(format!("{what} {path} 不是合法 JSON：{err}")))
}

fn parse_manifest(path: &str) -> Result<BackendManifest, Fault> {
    let value = read_value(path, "manifest")?;
    let manifest: BackendManifest = serde_json::from_value(value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是 atlas.backend/1：{err}")))?;
    let violations = manifest.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "{path} 的 manifest 不合格：{}",
            violations.join("；")
        )));
    }
    Ok(manifest)
}

fn parse_request_arg(arg: &str) -> Result<BackendRequest, Fault> {
    let (text, origin) = if Path::new(arg).is_file() {
        let text = fs::read_to_string(arg)
            .map_err(|err| Fault::Runtime(format!("读取请求 {arg} 失败：{err}")))?;
        (text, format!("请求文件 {arg}"))
    } else {
        (arg.to_string(), "内联请求".to_string())
    };
    let request: BackendRequest = serde_json::from_str(&text)
        .map_err(|err| Fault::Runtime(format!("{origin} 不是 atlas.backend_request/1：{err}")))?;
    let violations = request.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "{origin} 不合格：{}",
            violations.join("；")
        )));
    }
    Ok(request)
}

fn load_request(args: &Args) -> Result<BackendRequest, Fault> {
    let arg = args.flag("request").ok_or_else(|| {
        Fault::Usage(
            "缺 --request：给出一条 atlas.backend_request/1（文件路径或内联 JSON）".to_string(),
        )
    })?;
    parse_request_arg(arg)
}

// ---------------------------------------------------------------------------
// list
// ---------------------------------------------------------------------------
fn list(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let dir = registry_dir(&args)?;
    let registry = load_registry(&dir)?;
    if args.switch("json") {
        let items: Vec<Value> = registry
            .entries()
            .iter()
            .map(|entry| {
                json!({
                    "source": entry.source,
                    "manifest": entry.manifest,
                })
            })
            .collect();
        let text =
            serde_json::to_string_pretty(&items).map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    println!(
        "{:<24} {:<12} {:<14} {:<10} {:<10} source",
        "id", "kind", "transport", "available", "caps"
    );
    for entry in registry.entries() {
        let manifest = &entry.manifest;
        println!(
            "{:<24} {:<12} {:<14} {:<10} {:<10} {}",
            manifest.id,
            manifest.kind.as_str(),
            manifest.transport.kind.as_str(),
            match manifest.available {
                Some(true) => "true",
                Some(false) => "false",
                None => "unknown",
            },
            manifest.capabilities.len(),
            entry.source
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// check
// ---------------------------------------------------------------------------
fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "backend 产物")?;
    let value = read_value(path, "产物")?;
    let schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or("")
        .to_string();
    let violations = match schema.as_str() {
        SCHEMA_BACKEND => parse_and_check::<BackendManifest>(value, BackendManifest::violations)?,
        SCHEMA_BACKEND_REQUEST => {
            parse_and_check::<BackendRequest>(value, BackendRequest::violations)?
        }
        SCHEMA_BACKEND_RESULT => {
            parse_and_check::<BackendResult>(value, BackendResult::violations)?
        }
        SCHEMA_BACKEND_SELECTION => {
            parse_and_check::<BackendSelection>(value, BackendSelection::violations)?
        }
        other => {
            return Err(Fault::Usage(format!(
                "schema `{other}` 不是 backend 系列；可检查 {SCHEMA_BACKEND} / {SCHEMA_BACKEND_REQUEST} / {SCHEMA_BACKEND_RESULT} / {SCHEMA_BACKEND_SELECTION}"
            )));
        }
    };
    if args.switch("json") {
        let text = serde_json::to_string_pretty(&json!({
            "ok": violations.is_empty(),
            "schema": schema,
            "violations": violations,
        }))
        .map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
    } else if violations.is_empty() {
        println!("[ok] {schema}：语义检查通过（{}）", path);
    } else {
        println!("[fail] {schema}：{} 条违规", violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(Fault::Runtime(format!(
            "{path} 有 {} 条语义违规（见上）",
            violations.len()
        )))
    }
}

fn parse_and_check<T>(value: Value, check: fn(&T) -> Vec<String>) -> Result<Vec<String>, Fault>
where
    T: serde::de::DeserializeOwned,
{
    let parsed: T = serde_json::from_value(value)
        .map_err(|err| Fault::Runtime(format!("产物契约不成立：{err}")))?;
    Ok(check(&parsed))
}

// ---------------------------------------------------------------------------
// register
// ---------------------------------------------------------------------------
fn register(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["force"])?;
    let dir = explicit_registry_dir(args.flag("dir"))?.ok_or_else(|| Fault::Usage(
        "注册后端需要指定可写目录 --dir 或 ATLAS_BACKENDS".into(),
    ))?;
    if args.positional.is_empty() {
        return Err(Fault::Usage(
            "缺 manifest 文件；用法见 atlas backend --help".to_string(),
        ));
    }
    // 先全部校验，再写入，避免「前几份注册了、后一份是坏的」这种半完成状态。
    let mut parsed = Vec::with_capacity(args.positional.len());
    for path in &args.positional {
        parsed.push((path.clone(), parse_manifest(path)?));
    }
    for (path, manifest) in parsed {
        let (target, written) = register_manifest(&dir, &manifest, args.switch("force"))
            .map_err(|err| Fault::Runtime(backend_error(&err)))?;
        if written {
            println!("[ok] 注册 {path} -> {}", target.display());
        } else {
            println!(
                "[unchanged] {path} -> {}（内容相同，未重写）",
                target.display()
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// resolve
// ---------------------------------------------------------------------------
fn resolve(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let dir = registry_dir(&args)?;
    let mut request = load_request(&args)?;
    if let Some(backend) = args.flag("backend") {
        request.backend = backend.to_string();
    }
    let registry = load_registry(&dir)?;
    let selection = registry.resolve(&request);
    let violations = selection.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "解析结果自检失败（这是 Atlas 的 bug）：{}",
            violations.join("；")
        )));
    }
    if args.switch("json") {
        let text = serde_json::to_string_pretty(&selection)
            .map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    println!(
        "请求 backend={} quantity={} pathway={} model={} corpus={}",
        if selection.identity.backend.is_empty() {
            "*"
        } else {
            &selection.identity.backend
        },
        selection.identity.quantity,
        display_pathway(&selection.identity.pathway),
        selection.identity.model,
        selection.identity.corpus.as_deref().unwrap_or("-")
    );
    if selection.matches.is_empty() {
        println!("[无匹配] 没有后端能接这条请求");
    }
    for item in &selection.matches {
        println!(
            "[匹配] {} kind={} transport={} units={:?} source={}",
            item.backend, item.kind, item.transport, item.units, item.source
        );
    }
    for item in &selection.misses {
        println!("[缺失] {}：{}", item.backend, item.reason);
    }
    Ok(())
}

fn display_pathway(pathway: &str) -> &str {
    if pathway.is_empty() {
        "-"
    } else {
        pathway
    }
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------
fn run_one(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let dir = registry_dir(&args)?;
    let mut request = load_request(&args)?;
    if let Some(backend) = args.flag("backend") {
        request.backend = backend.to_string();
    }
    let timeout = timeout_of(&args)?;
    let registry = load_registry(&dir)?;

    let selection = registry.resolve(&request);
    let result = match selection.best_match(&request) {
        Some(best) => {
            let entry = registry.get(&best.backend).ok_or_else(|| {
                Fault::Runtime(format!(
                    "解析结果指向 `{}`，但注册表里查不到（这是 Atlas 的 bug）",
                    best.backend
                ))
            })?;
            // 请求没有指定后端时，把选中的 id 写进交给后端的规范请求，
            // 这样后端回显的 identity 就是真实执行者。
            let mut effective = request.clone();
            effective.backend = best.backend.clone();
            eprintln!(
                "[backend] 使用 {}（transport={}）",
                best.backend, best.transport
            );
            atlas_backend::invoke(execution_entry(entry)?.as_ref(), &effective, timeout)
        }
        None => {
            let reason = if selection.misses.is_empty() {
                format!(
                    "注册目录 `{}` 里没有任何后端；请先 atlas backend register 一份 manifest",
                    dir.display()
                )
            } else {
                selection
                    .misses
                    .iter()
                    .map(|item| format!("{}：{}", item.backend, item.reason))
                    .collect::<Vec<_>>()
                    .join("；")
            };
            BackendResult::synthesized(
                &request,
                BackendStatus::NeedsBackend,
                reason,
                ResultProvenance::default(),
            )
        }
    };

    let violations = result.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "结果自检失败（这是 Atlas 的 bug）：{}",
            violations.join("；")
        )));
    }
    let text =
        serde_json::to_string_pretty(&result).map_err(|err| Fault::Runtime(err.to_string()))?;
    match args.flag("out") {
        Some(path) => {
            fs::write(path, format!("{text}\n"))
                .map_err(|err| Fault::Runtime(format!("写结果 {path} 失败：{err}")))?;
            println!("[{}] {path}", result.status.as_str());
        }
        None => println!("{text}"),
    }
    if result.status == BackendStatus::Error {
        return Err(Fault::Runtime(format!(
            "后端返回 error：{}",
            result.reason.as_deref().unwrap_or("（没有 reason）")
        )));
    }
    Ok(())
}

pub(crate) fn timeout_of(args: &Args) -> Result<Option<Duration>, Fault> {
    let Some(text) = args.flag("timeout-ms") else {
        return Ok(None);
    };
    let millis: u64 = text
        .parse()
        .map_err(|_| Fault::Usage("--timeout-ms 必须是正整数（毫秒）".to_string()))?;
    if millis == 0 {
        return Err(Fault::Usage(
            "--timeout-ms 必须大于 0；不设超时就删掉该参数".to_string(),
        ));
    }
    Ok(Some(Duration::from_millis(millis)))
}
