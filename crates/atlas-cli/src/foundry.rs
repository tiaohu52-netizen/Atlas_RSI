//! `atlas foundry`：虚构模型工件的发现入口。
//!
//! 虚构模型不是另一条执行旁路：工件是 `atlas.model_spec/1` 铸造出的 HF CausalLM
//! 目录，装载用 `foundry:<id>`，之后与 `hf:` 走**同一条** worker / 测量 / 消费链。
//! 这里只做两件事：列出工件、读取一个工件自己的声明与规格出处。

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::{Args, Fault};

const USAGE: &str = "\
用法:
  atlas foundry list [--dir <工件目录>] [--json]
  atlas foundry inspect <id> [--dir <工件目录>] [--json]

虚构模型是合法模型来源：`atlas measurement capture --model foundry:<id>`
与 `hf:` 走同一条 worker / 测量 / 消费链。
工件目录默认是 `<Atlas>/foundry/artifacts`，可用 --dir 或 ATLAS_FOUNDRY_DIR 覆盖。";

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
        "inspect" => inspect(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 foundry 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn list(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let dir = artifacts_dir(args.flag("dir"))?;
    let mut models = Vec::new();
    let entries = fs::read_dir(&dir).map_err(|err| {
        Fault::Runtime(format!("读取工件目录 {} 失败：{err}", dir.display()))
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| Fault::Runtime(format!("遍历工件目录失败：{err}")))?;
        let path = entry.path();
        let config = path.join("config.json");
        if !path.is_dir() || !config.is_file() {
            continue;
        }
        let cfg = read_json(&config)?;
        models.push(json!({
            "id": path.file_name().and_then(|name| name.to_str()).unwrap_or(""),
            "path": path.display().to_string(),
            "model_type": cfg.get("model_type").cloned().unwrap_or(Value::Null),
            "hidden_size": cfg.get("hidden_size").cloned().unwrap_or(Value::Null),
            "num_hidden_layers": cfg.get("num_hidden_layers").cloned().unwrap_or(Value::Null),
            "vocab_size": cfg.get("vocab_size").cloned().unwrap_or(Value::Null),
        }));
    }
    models.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });
    if args.switch("json") {
        let report = json!({
            "dir": dir.display().to_string(),
            "count": models.len(),
            "models": models,
        });
        print_json(&report)?;
    } else {
        println!("虚构模型工件目录: {}（{}）", dir.display(), models.len());
        for model in &models {
            println!(
                "{}\t{}\thidden={} layers={} vocab={}\t-> foundry:{}",
                model["id"].as_str().unwrap_or("?"),
                model["model_type"].as_str().unwrap_or("?"),
                scalar(&model["hidden_size"]),
                scalar(&model["num_hidden_layers"]),
                scalar(&model["vocab_size"]),
                model["id"].as_str().unwrap_or("?"),
            );
        }
    }
    Ok(())
}

fn inspect(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let id = args.at(0, "虚构模型 id 或工件目录")?;
    let dir = artifacts_dir(args.flag("dir"))?;
    let direct = PathBuf::from(id);
    let path = if direct.is_dir() { direct } else { dir.join(id) };
    let config_path = path.join("config.json");
    if !path.is_dir() {
        return Err(Fault::Runtime(format!(
            "找不到虚构模型工件 {}（工件目录 {}）",
            path.display(),
            dir.display()
        )));
    }
    if !config_path.is_file() {
        return Err(Fault::Runtime(format!(
            "{} 里没有 config.json，不是可装载的 HF 工件",
            path.display()
        )));
    }
    let cfg = read_json(&config_path)?;
    let spec_path = spec_for(&path);
    let spec_doc = match &spec_path {
        Some(spec) => Some(read_json(spec)?),
        None => None,
    };
    let name = path
        .file_name()
        .and_then(|item| item.to_str())
        .unwrap_or(id)
        .to_string();
    let use_spec = format!("foundry:{name}");
    let model = presence(&path.join("model.safetensors"));
    let planted = presence(&path.join("planted.safetensors"));
    let tokenizer = presence(&path.join("tokenizer.json"))
        .or(presence(&path.join("tokenizer_config.json")));
    let files = json!({
        "model": model.as_json(),
        "planted": planted.as_json(),
        "tokenizer": tokenizer.as_json(),
    });
    if args.switch("json") {
        let spec = match (&spec_path, &spec_doc) {
            (Some(spec_path), Some(doc)) => json!({
                "path": spec_path.display().to_string(),
                "meta": doc.get("meta").cloned().unwrap_or(Value::Null),
                "architecture": doc.get("architecture").cloned().unwrap_or(Value::Null),
            }),
            _ => Value::Null,
        };
        let report = json!({
            "id": name,
            "path": path.display().to_string(),
            "config": cfg,
            "files": files,
            "spec": spec,
            "use": use_spec,
        });
        print_json(&report)?;
    } else {
        println!("id: {name}");
        println!("path: {}", path.display());
        println!(
            "config: {} / {}  hidden={} layers={} vocab={}",
            cfg.get("architectures")
                .and_then(|value| value.get(0))
                .and_then(Value::as_str)
                .unwrap_or("?"),
            cfg.get("model_type").and_then(Value::as_str).unwrap_or("?"),
            scalar(&cfg["hidden_size"]),
            scalar(&cfg["num_hidden_layers"]),
            scalar(&cfg["vocab_size"]),
        );
        println!(
            "files: model={} planted={} tokenizer={}",
            yes_no(&files["model"]),
            yes_no(&files["planted"]),
            yes_no(&files["tokenizer"]),
        );
        match (&spec_path, &spec_doc) {
            (Some(spec_path), Some(doc)) => println!(
                "spec: {} (id={}, generator={})",
                spec_path.display(),
                doc.pointer("/meta/id").and_then(Value::as_str).unwrap_or("?"),
                doc.pointer("/meta/generator_version")
                    .and_then(Value::as_str)
                    .unwrap_or("?"),
            ),
            _ => println!("spec: 缺（工件仍可装载，但失去规格出处）"),
        }
        println!("use: {use_spec}");
    }
    Ok(())
}

/// 显式目录优先，其后查找产物目录、项目目录和相对路径。
fn artifacts_dir(explicit: Option<&str>) -> Result<PathBuf, Fault> {
    if let Some(dir) = explicit {
        return Ok(PathBuf::from(dir));
    }
    if let Ok(dir) = std::env::var("ATLAS_FOUNDRY_DIR") {
        if !dir.trim().is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let mut candidates = Vec::new();
    for variable in ["ATLAS_WORK", "ATLAS_ROOT"] {
        if let Some(root) = std::env::var_os(variable).filter(|path| !path.is_empty()) {
            let root = PathBuf::from(root);
            if variable == "ATLAS_ROOT" {
                if let Some(parent) = root.parent() {
                    candidates.push(parent.join("foundry").join("artifacts"));
                }
            }
            candidates.push(root.join("foundry").join("artifacts"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(exe) = exe.canonicalize() {
            // `<repo>/target/debug/atlas` ⇒ repo → Atlas
            let repo = exe
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent);
            if let Some(repo) = repo {
                if let Some(root) = repo.parent() {
                    candidates.push(root.join("foundry").join("artifacts"));
                }
                candidates.push(repo.join("fixtures").join("foundry").join("artifacts"));
            }
        }
    }
    candidates.push(PathBuf::from("../foundry/artifacts"));
    candidates.push(PathBuf::from("foundry/artifacts"));
    for candidate in &candidates {
        if candidate.is_dir() {
            return Ok(candidate.clone());
        }
    }
    Err(Fault::Runtime(format!(
        "找不到虚构模型工件目录；查过：{}。用 --dir 或 ATLAS_FOUNDRY_DIR 指定。",
        candidates
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

/// 工件自己的规格：同目录 `spec.json`，或 `<foundry>/specs/<id>.json`。
fn spec_for(artifact: &Path) -> Option<PathBuf> {
    let local = artifact.join("spec.json");
    if local.is_file() {
        return Some(local);
    }
    let name = artifact.file_name()?.to_str()?;
    let candidate = artifact.parent()?.parent()?.join("specs").join(format!("{name}.json"));
    candidate.is_file().then_some(candidate)
}

fn read_json(path: &Path) -> Result<Value, Fault> {
    let bytes = fs::read(path)
        .map_err(|err| Fault::Runtime(format!("读取 {} 失败：{err}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|err| Fault::Runtime(format!("{} 不是合法 JSON：{err}", path.display())))
}

fn print_json(value: &Value) -> Result<(), Fault> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|err| Fault::Runtime(format!("序列化输出失败：{err}")))?;
    println!("{text}");
    Ok(())
}

fn scalar(value: &Value) -> String {
    match value {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        _ => "?".to_string(),
    }
}

/// 单个候选文件的三种状态：可读的普通文件 / 确定没有 / 取不到（不能判定）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Presence {
    Present,
    Absent,
    Unknown,
}

impl Presence {
    /// 三值或：任一为真即真；否则只要有一项取不到就是未知；两项都确定没有才是没有。
    fn or(self, other: Presence) -> Presence {
        match (self, other) {
            (Presence::Present, _) | (_, Presence::Present) => Presence::Present,
            (Presence::Unknown, _) | (_, Presence::Unknown) => Presence::Unknown,
            _ => Presence::Absent,
        }
    }

    fn as_json(self) -> Value {
        match self {
            Presence::Present => Value::Bool(true),
            Presence::Absent => Value::Bool(false),
            Presence::Unknown => Value::Null,
        }
    }
}

fn presence(path: &Path) -> Presence {
    match fs::metadata(path) {
        Ok(meta) => {
            if meta.is_file() {
                Presence::Present
            } else {
                Presence::Absent
            }
        }
        // 路径不存在是确定的「没有」；其余 I/O 失败（符号链接成环、权限等）是「取不到」。
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Presence::Absent,
        Err(_) => Presence::Unknown,
    }
}

fn yes_no(value: &Value) -> &'static str {
    match value {
        Value::Bool(true) => "yes",
        Value::Bool(false) => "no",
        _ => "unknown",
    }
}
