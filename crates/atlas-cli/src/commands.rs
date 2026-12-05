use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

use atlas_core::{BundleMeta, WorkerResponse};
use atlas_store::{Store, ValuePayload};

use crate::{Args, Fault};

mod cooperation_check;
mod cooperative_receipt;

// ---------------------------------------------------------------------------
/// 统一消费入口：把唯一协议事实源原样导出，供 Python / 外部调用方查询。
/// CLI 不自己定义版本、接口名或通道名，也不重新计算它们。
pub(crate) fn cmd_protocol(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let contract = atlas_core::worker_protocol_contract();
    if args.switch("json") {
        println!("{}", serde_json::to_string(contract).unwrap_or_default());
    } else {
        println!("{}", serde_json::to_string_pretty(contract).unwrap_or_default());
    }
    Ok(())
}

/// CLI 统一消费层：组件 / worker / Python 纪律引擎**生产数据**，CLI 只消费。
/// 这里不计算任何结果，只标注来源与协议版本；形状错误由消费方报出，不兜底。
fn consume_value(value: Value, source: &str) -> Value {
    serde_json::json!({
        "consumer": "atlas.consume",
        "source": source,
        "protocol_version": atlas_core::worker_protocol_version(),
        "result": value,
    })
}

fn emit_consumed(values: &[Value], pretty: bool) {
    let doc = if values.len() == 1 {
        values[0].clone()
    } else {
        Value::Array(values.to_vec())
    };
    let rendered = if pretty {
        serde_json::to_string_pretty(&doc)
    } else {
        serde_json::to_string(&doc)
    };
    println!("{}", rendered.unwrap_or_default());
}

pub(crate) fn python_module(root: &Path, module: &str, program: &str) -> Result<Command, Fault> {
    let package = root.join("atlas_runtime");
    for path in [package.join("__init__.py"), package.join(format!("{module}.py"))] {
        if !path.is_file() {
            return Err(Fault::Runtime(format!("Atlas 运行时缺少 Python 模块文件 {}", path.display())));
        }
    }
    let mut command = Command::new(crate::worker::python_command(None));
    // An explicit leading path also works with embedded interpreters and foreign caller directories.
    let entry = format!("import sys\nsys.path.insert(0, sys.argv.pop(1))\n{program}");
    command.arg("-c").arg(entry).arg(root).env("PYTHONIOENCODING", "utf-8");
    crate::worker::configure_worker_environment(&mut command)?;
    Ok(command)
}

/// 纪律反向检查由 `scripts/discipline_check.py` 生产，CLI 统一消费其结果。
/// Python 侧的检查结果因此成为 CLI 内部可见的规则，不是第二套入口。
pub(crate) fn cmd_discipline(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let root = crate::worker::runtime_root()?.path;
    let rules = root.join("discipline").join("rules.json");
    if !rules.is_file() {
        return Err(Fault::Runtime(format!("discipline 需要 Atlas 源码和规则文件 {}", rules.display())));
    }
    let program = concat!(
        "import json; from atlas_runtime.discipline import run; ",
        "print(json.dumps(run(), ensure_ascii=False))");
    let output = python_module(&root, "discipline", program)?
        .current_dir(&root)
        .output()
        .map_err(|err| Fault::Runtime(format!("纪律引擎无法启动：{err}")))?;
    if !output.status.success() {
        return Err(Fault::Runtime(format!(
            "纪律引擎执行失败：{}", String::from_utf8_lossy(&output.stderr))));
    }
    let value: Value = serde_json::from_slice(&output.stdout)
        .map_err(|err| Fault::Runtime(format!("纪律引擎输出不是 JSON：{err}")))?;
    let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
    emit_consumed(&[consume_value(value, "discipline-engine")], !args.switch("json"));
    if !ok {
        return Err(Fault::Runtime("纪律检查存在违规（见 violations）".to_string()));
    }
    Ok(())
}

/// 统一结果出口：读 NDJSON（文件 --input 或 stdin），逐行标注来源后输出。
/// 能认出 worker 响应行（用 Rust 协议类型解析），其余一律作为组件产物消费。
/// 人类模式经统一呈现层把 bundle 渲染成卡片（与 `atlas report` 同一呈现器）；
/// `--json` 保持纯标注包裹，供机器消费。任何产物都消费 + 呈现，没有只供直读的终点。
pub(crate) fn cmd_consume(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let text = match args.flag("input") {
        Some(path) => fs::read_to_string(path)
            .map_err(|err| Fault::Runtime(format!("读不到 {path}：{err}")))?,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)
                .map_err(|err| Fault::Runtime(format!("读 stdin 失败：{err}")))?;
            buf
        }
    };
    // 响应变体名从唯一协议事实源推导，消费方不写第二份词表。
    let variants = atlas_core::worker_protocol_contract()["variants"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let mut consumed = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .map_err(|err| Fault::Runtime(format!("第 {} 行不是 JSON：{err}", index + 1)))?;
        let is_worker = serde_json::from_value::<WorkerResponse>(value.clone()).is_ok()
            || value.as_object().map_or(false, |object| {
                object.keys().any(|key| variants.contains_key(key.as_str()))
            });
        consumed.push(consume_value(value, if is_worker { "worker" } else { "component" }));
    }
    if consumed.is_empty() {
        return Err(Fault::Usage("没有可消费的结果（--input <file> 或 stdin NDJSON）".into()));
    }
    if args.switch("json") {
        emit_consumed(&consumed, false);
    } else {
        crate::present::present_consumed(&consumed);
    }
    Ok(())
}

/// Python 工具的统一入口：Rust CLI 拉起工具模块，工具本身不解析 argv、
/// 不持有 `__main__`、不各自装 argparse。工具清单在唯一数据表里。
pub(crate) fn cmd_tool(argv: &[String]) -> Result<(), Fault> {
    let name = argv.first().ok_or_else(|| Fault::Usage(
        "atlas tool <name> [args]；清单见 atlas_runtime/data/py_discipline.json".to_string()))?;
    let program = concat!(
        "import sys\n",
        "from atlas_runtime.tool_entry import run\n",
        "sys.exit(run(sys.argv[1], sys.argv[2:]))\n");
    let root = crate::worker::runtime_root()?.path;
    if !root.join("scripts").is_dir() {
        return Err(Fault::Runtime(format!(
            "atlas tool {name} 需要 Atlas 源码中的开发工具目录 {}", root.join("scripts").display()
        )));
    }
    let output = python_module(&root, "tool_entry", program)?
        .arg(name).args(&argv[1..])
        .current_dir(&root)
        .output()
        .map_err(|err| Fault::Runtime(format!("工具入口无法启动：{err}")))?;
    print!("{}", String::from_utf8_lossy(&output.stdout));
    if !output.status.success() {
        return Err(Fault::Runtime(
            String::from_utf8_lossy(&output.stderr).trim().to_string()));
    }
    Ok(())
}

/// IR 保障器的一等 CLI 入口：`derive` 程序化生成并求值 IR，
/// `check` / `guard` 判定 IR 文档能否作为契约（手写未标注者一律失败）。
/// Python 生成结果仍由 CLI 统一消费，不另立出口。
pub(crate) fn cmd_ir(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let mode = args.positional.first()
        .ok_or_else(|| Fault::Usage("atlas ir derive|check|guard ...".to_string()))?.clone();
    let root = crate::worker::runtime_root()?.path;
    let target = match (mode.as_str(), args.positional.get(1)) {
        ("check", None) => return Err(Fault::Usage("atlas ir check 需要 IR 文档路径".into())),
        (_, Some(path)) => PathBuf::from(path),
        ("guard", None) => std::env::var_os("ATLAS_IR_ROOT").map(PathBuf::from)
            .unwrap_or_else(|| root.join("ir")),
        _ => PathBuf::new(),
    };
    if mode == "guard" && !target.is_dir() {
        return Err(Fault::Runtime(format!("IR 文档目录不存在：{}", target.display())));
    }
    let program = concat!(
        "import json,sys\n",
        "from atlas_runtime import ir_guard as g\n",
        "mode=sys.argv[1]; arg=sys.argv[2] if len(sys.argv)>2 else ''\n",
        "if mode=='derive':\n",
        "    req=json.load(sys.stdin); out={'ok':True,'result':g.derive(req['readings'],req['folds'])}\n",
        "elif mode=='check':\n",
        "    r=g.check_document(json.load(open(arg))); out={'ok':r['status']!='invalid','result':r}\n",
        "elif mode=='guard':\n",
        "    r=g.guard_directory(arg or 'ir'); out={'ok':r['ok'],'result':r}\n",
        "else:\n",
        "    out={'ok':False,'result':{'error':'unknown ir mode'}}\n",
        "print(json.dumps(out,ensure_ascii=False))\n",
    );
    let mut child = python_module(&root, "ir_guard", program)?
        .arg(&mode).arg(&target)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn()
        .map_err(|err| Fault::Runtime(format!("IR 保障器无法启动：{err}")))?;
    if mode == "derive" {
        let text = match args.flag("input") {
            Some(path) => fs::read_to_string(path)
                .map_err(|err| Fault::Runtime(format!("读不到 {path}：{err}")))?,
            None => {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)
                    .map_err(|err| Fault::Runtime(format!("读 stdin 失败：{err}")))?;
                buf
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text.as_bytes())
                .map_err(|err| Fault::Runtime(format!("写 IR 请求失败：{err}")))?;
        }
    }
    let output = child.wait_with_output()
        .map_err(|err| Fault::Runtime(format!("IR 保障器未结束：{err}")))?;
    if !output.status.success() {
        return Err(Fault::Runtime(format!(
            "IR 保障器失败：{}", String::from_utf8_lossy(&output.stderr))));
    }
    let value: Value = serde_json::from_slice(&output.stdout)
        .map_err(|err| Fault::Runtime(format!("IR 保障器输出不是 JSON：{err}")))?;
    let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let result = value.get("result").cloned().unwrap_or(Value::Null);
    emit_consumed(&[consume_value(result, "ir-guard")], !args.switch("json"));
    if !ok {
        return Err(Fault::Runtime("IR 保障器判定失败（见上方结果）".to_string()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
pub(crate) fn cmd_schema(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["list", "all", "versions"])?;
    if args.switch("list") {
        for entry in atlas_registry::entries() {
            println!("{}\t{}\t{}", entry.kind, entry.schema_id, entry.family);
        }
        return Ok(());
    }
    if args.switch("versions") {
        // name \t version \t schema id \t state \t family
        // 消费侧（Python 生成表）按 (名称, 版本) 取 id，不再自写字面量；名单只在 Rust 声明。
        for record in atlas_registry::versioned_ids() {
            println!(
                "{}\t{}\t{}\t{}\t{}",
                record.name,
                record.version,
                record.schema_id,
                record.state.as_str(),
                record.family.unwrap_or("")
            );
        }
        return Ok(());
    }
    if args.switch("all") {
        let dir = args
            .flag("out")
            .ok_or_else(|| Fault::Usage("--all 需要 --out <dir>".to_string()))?;
        let dir = PathBuf::from(dir);
        fs::create_dir_all(&dir)
            .map_err(|err| Fault::Runtime(format!("建目录 {} 失败：{err}", dir.display())))?;
        for entry in atlas_registry::entries() {
            let schema = atlas_registry::schema_of(entry.kind).ok_or_else(|| {
                Fault::Runtime(format!("注册表 kind `{}` 无法生成 schema", entry.kind))
            })?;
            let text = serde_json::to_string_pretty(&schema)
                .map_err(|err| Fault::Runtime(err.to_string()))?;
            let path = dir.join(atlas_registry::file_name(entry.kind));
            fs::write(&path, text.as_bytes())
                .map_err(|err| Fault::Runtime(format!("写 {} 失败：{err}", path.display())))?;
            println!("[ok] {}", path.display());
        }
        return Ok(());
    }
    let kind = match args.flag("kind") {
        Some(kind) => kind.to_string(),
        None => {
            return Err(Fault::Usage(format!(
                "缺 --kind：可选 {}；或传 --list / --all",
                atlas_registry::kinds().join(" / ")
            )))
        }
    };
    let schema = atlas_registry::schema_of(&kind).ok_or_else(|| {
        Fault::Usage(format!(
            "--kind 只能是 {}；传 --list 可查看全量注册表",
            atlas_registry::kinds().join(" / ")
        ))
    })?;
    let text =
        serde_json::to_string_pretty(&schema).map_err(|err| Fault::Runtime(err.to_string()))?;
    match args.flag("out") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            fs::create_dir_all(&dir)
                .map_err(|err| Fault::Runtime(format!("建目录 {} 失败：{err}", dir.display())))?;
            let path = dir.join(atlas_registry::file_name(&kind));
            fs::write(&path, text.as_bytes())
                .map_err(|err| Fault::Runtime(format!("写 {} 失败：{err}", path.display())))?;
            println!("[ok] {}", path.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// atlas check
// ---------------------------------------------------------------------------
/// 打印三层闸规则表：`层\t规则 id\t适用 kind`，末行是两层计数。
///
/// **为什么从 `atlas-check` 取数**：counts 只来自 `rules()` / `lint_rules()` /
/// `infer_rules()` 这一份表；CLI 不维护第二份数字，表一变这里跟着变。
/// `--json` 输出同一份数据的机器可读形式（total / layers / rules）。
fn print_rules(as_json: bool) -> Result<(), Fault> {
    let lint = atlas_check::lint_rules();
    let infer = atlas_check::infer_rules();
    let total = atlas_check::rules().len();
    if as_json {
        let mut rules = Vec::with_capacity(total);
        for (layer, table) in [("lint", lint), ("infer", infer)] {
            for rule in table {
                rules.push(serde_json::json!({
                    "layer": layer,
                    "id": rule.id,
                    "kind": rule.kind,
                    "threshold": rule.threshold,
                    "remediation": rule.remediation,
                }));
            }
        }
        let payload = serde_json::json!({
            "total": total,
            "layers": {"lint": lint.len(), "infer": infer.len()},
            "rules": rules,
        });
        // 表格本身就是数据，序列化失败只可能是内部类型错误；仍按运行失败报告。
        println!(
            "{}",
            serde_json::to_string_pretty(&payload)
                .map_err(|err| Fault::Runtime(format!("规则表无法序列化：{err}")))?
        );
        return Ok(());
    }
    println!("# 层\t规则 id\t适用 kind");
    for rule in lint {
        println!("lint\t{}\t{}", rule.id, rule.kind);
    }
    for rule in infer {
        println!("infer\t{}\t{}", rule.id, rule.kind);
    }
    println!(
        "# 共 {total} 条（lint {} / infer {}）",
        lint.len(),
        infer.len()
    );
    Ok(())
}

pub(crate) fn cmd_check(argv: &[String]) -> Result<(), Fault> {
    // 帮助是开关，不是缺值的参数（与其它入口一致）。
    if crate::args::print_help(&crate::usage_text(), argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &["json", "list-rules"])?;
    // `--list-rules` 是 check 的 flag（不是子命令）：直接打印规则表，
    // 不需要产物路径，也不走三层闸。
    if args.switch("list-rules") {
        return print_rules(args.switch("json"));
    }
    if let Some(bundle_path) = args.flag("bundle") {
        let artifacts = load_bundle(bundle_path)?;
        let report = atlas_check::check_bundle(&artifacts);
        if args.switch("json") {
            println!(
                "{}",
                serde_json::to_string_pretty(&report)
                    .map_err(|err| Fault::Runtime(err.to_string()))?
            );
        } else {
            print_bundle_report(&report);
        }
        if !report.ok() {
            let failed = report
                .per_artifact
                .iter()
                .filter(|entry| !entry.report.ok)
                .count();
            return Err(Fault::Runtime(format!(
                "bundle 门未通过：{failed} 份产物校验失败，{} 条跨产物违规，{} 条外部引用跳过",
                report.cross.len(),
                report.skipped_refs
            )));
        }
        return Ok(());
    }
    let path = args.at(0, "产物路径")?;
    let text =
        fs::read_to_string(path).map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    let artifact: Value = serde_json::from_str(&text)
        .map_err(|err| Fault::Runtime(format!("{path} 不是合法 JSON：{err}")))?;

    let store = args.flag("store").map(PathBuf::from)
        .or_else(|| std::env::var_os("ATLAS_STORE").map(PathBuf::from));
    let (kind, report) = check_document(&artifact, args.flag("kind"), store.as_deref())?;
    if args.switch("json") {
        // PROTOCOL §3 的机器可读形状：{ok, checks:[{name,ok,details}]}
        // —— atlas-check 的 CheckReport 本身就是这个形状，直接透传，不重排字段。
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|err| Fault::Runtime(err.to_string()))?
        );
    } else {
        for entry in &report.checks {
            println!("[{}] {}", atlas_check::entry_label(entry), entry.name);
            for detail in &entry.details {
                println!("       {detail}");
            }
        }
        println!(
            "[{}] {} 项检查（产物种类 {kind}）",
            atlas_check::report_label(&report),
            report.checks.len()
        );
    }

    if !report.ok {
        return Err(Fault::Runtime(atlas_check::failure_message(&report)));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
/// 按既有 check 的呈现格式打印 bundle 门汇总。
fn print_bundle_report(report: &atlas_check::BundleReport) {
    for entry in &report.per_artifact {
        for check in &entry.report.checks {
            println!(
                "[{}] 产物[{}] {}",
                atlas_check::entry_label(check),
                entry.index,
                check.name
            );
            for detail in &check.details {
                println!("       {detail}");
            }
        }
    }
    for item in &report.cross {
        println!("[fail] {}", item.rule_id);
        println!("       {}", item.message);
    }
    println!(
        "[{}] bundle 门：{} 份产物，{} 条跨产物违规，{} 条外部引用跳过",
        if report.ok() { "ok" } else { "fail" },
        report.per_artifact.len(),
        report.cross.len(),
        report.skipped_refs
    );
}

/// 装载 `--bundle`：目录（仅一层 `.json` 文件，按文件名排序）、NDJSON 文件或 JSON 数组文件。
///
/// 任一文件或行解析失败都整体报错并列出文件名；不静默跳过。
fn load_bundle(path: &str) -> Result<Vec<Value>, Fault> {
    let target = Path::new(path);
    let metadata =
        fs::metadata(target).map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    if metadata.is_dir() {
        return load_bundle_directory(target);
    }
    let text = fs::read_to_string(target)
        .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    if text.trim_start().starts_with('[') {
        let value: Value = serde_json::from_str(&text).map_err(|err| {
            Fault::Runtime(format!("bundle 文件 {path} 不是合法 JSON 数组：{err}"))
        })?;
        return match value {
            Value::Array(items) => Ok(items),
            _ => Err(Fault::Runtime(format!("bundle 文件 {path} 不是 JSON 数组"))),
        };
    }
    let mut artifacts = Vec::new();
    let mut errors = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(value) => artifacts.push(value),
            Err(err) => errors.push(format!("{path} 第 {} 行：{err}", line_index + 1)),
        }
    }
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "bundle 文件 {path} 装载失败：{}",
            errors.join("；")
        )));
    }
    Ok(artifacts)
}

/// 装载目录：只取一层 `.json` 文件，按文件名排序后逐个解析为一份产物。
fn load_bundle_directory(target: &Path) -> Result<Vec<Value>, Fault> {
    let entries = fs::read_dir(target)
        .map_err(|err| Fault::Runtime(format!("读目录 {} 失败：{err}", target.display())))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|err| Fault::Runtime(format!("读目录 {} 失败：{err}", target.display())))?;
        let file_path = entry.path();
        if !file_path.is_file() {
            continue;
        }
        if file_path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            files.push(file_path);
        }
    }
    files.sort_by(|left, right| left.file_name().cmp(&right.file_name()));
    let mut artifacts = Vec::new();
    let mut errors = Vec::new();
    for file_path in files {
        match fs::read_to_string(&file_path) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(value) => artifacts.push(value),
                Err(err) => errors.push(format!("{}：{err}", file_path.display())),
            },
            Err(err) => errors.push(format!("{}：{err}", file_path.display())),
        }
    }
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "bundle 目录 {} 装载失败：{}",
            target.display(),
            errors.join("；")
        )));
    }
    Ok(artifacts)
}

// ---------------------------------------------------------------------------
pub(crate) fn check_document(
    artifact: &Value,
    requested_kind: Option<&str>,
    store: Option<&Path>,
) -> Result<(String, atlas_check::CheckReport), Fault> {
    let live_output=cooperative_receipt::live_output(artifact,requested_kind);
    let artifact=live_output.as_ref().map_or(artifact, |(value,_)| *value);
    let kind = requested_kind.or_else(|| atlas_check::detect_kind(artifact))
        .ok_or_else(|| Fault::Usage("无法从产物识别 schema，请指定 kind（atlas schema --list）".into()))?;
    let mut report = if kind == "recursion_report_2" {
        let (catalog, approved) = crate::catalog::discover()?;
        let context = crate::catalog::check_context(&catalog, &approved)?;
        atlas_check::check_artifact_with_context(kind, artifact, Some(&context))
    } else {
        atlas_check::check_artifact(kind, artifact)
    };
    cooperation_check::append(artifact, &mut report, store);
    cooperative_receipt::check_nested_operation(artifact,&mut report);
    if let Some((_,entry))=live_output { report.ok &= entry.ok; report.checks.push(entry); }
    let model_edit = if kind == "model_edit_result" {
        Some(artifact)
    } else if artifact["schema"] == atlas_assembly::SCHEMA_OPERATION_RESULT {
        let value = &artifact["output"]["value"];
        (atlas_check::detect_kind(value) == Some("model_edit_result")).then_some(value)
    } else {
        None
    };
    if let Some(artifact) = model_edit {
        let replay = atlas_check::check_stored_model_edit(artifact, store);
        report.ok &= replay.ok;
        report.checks.push(replay);
    }
    Ok((kind.into(), report))
}

// atlas store
// ---------------------------------------------------------------------------
pub(crate) fn cmd_store(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let sub = args.at(0, "store 子命令（put / ls / show）")?.to_string();
    let store = open_store(args.flag("store"))?;
    match sub.as_str() {
        "put" => {
            let files: Vec<String> = args.positional[1..].to_vec();
            store_put(&store, &files)
        }
        "ls" => {
            let snapshot = args.positional.get(1).map(|s| s.as_str());
            store_ls(&store, snapshot)
        }
        "show" => store_show(&store, args.at(1, "快照 id")?),
        other => Err(Fault::Usage(format!(
            "未知 store 子命令 {other:?}（put / ls / show）"
        ))),
    }
}

/// 库根：--store > 环境变量 ATLAS_STORE > ./atlas-store。
pub(crate) fn open_store(root: Option<&str>) -> Result<Store, Fault> {
    let root = root
        .map(|s| s.to_string())
        .or_else(|| std::env::var("ATLAS_STORE").ok())
        .unwrap_or_else(|| "atlas-store".to_string());
    Store::open(&root).map_err(|err| Fault::Runtime(format!("打开 store {root} 失败：{err}")))
}

/// JSON 值的形状名（报错时点名用，不猜）。
pub(crate) fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "布尔",
        Value::Number(_) => "数字",
        Value::String(_) => "字符串",
        Value::Array(_) => "数组",
        Value::Object(_) => "对象",
    }
}

/// 存一个文件。
///
/// **为什么按契约类型解而不是手剥 JSON**：协议响应行是 `{"bundle": {...}}` **单层**
/// （atlas-core 的 `WorkerResponse::Bundle(BundleMeta)` 是 newtype 变体，
/// 线上不多包一层）。用 `WorkerResponse` 解 ⇒ 形状不对立刻报错，
/// 不会把「多包了一层」的坏行当普通 blob 悄悄存进去。
fn store_put(store: &Store, files: &[String]) -> Result<(), Fault> {
    if files.is_empty() {
        return Err(Fault::Usage("store put 至少给一个文件".to_string()));
    }
    for file in files {
        let bytes =
            fs::read(file).map_err(|err| Fault::Runtime(format!("读 {file} 失败：{err}")))?;
        let as_json: Option<Value> = serde_json::from_slice::<Value>(&bytes).ok();
        let looks_like_response =
            matches!(&as_json, Some(Value::Object(map)) if map.contains_key("bundle"));
        if looks_like_response {
            let meta: BundleMeta = match serde_json::from_slice::<WorkerResponse>(&bytes) {
                Ok(WorkerResponse::Bundle(meta)) => *meta,
                Ok(_) => {
                    return Err(Fault::Runtime(format!(
                    "{file} 是协议响应行，但不是 bundle 行（协议 §1.2 只能是 bundle/done/error）"
                )))
                }
                Err(err) => {
                    return Err(Fault::Runtime(format!(
                        "{file} 里的 bundle 不符合协议 §1.2：{err}"
                    )))
                }
            };
            let data = b64_decode(&meta.value.data_base64)
                .map_err(|err| Fault::Runtime(format!("{file} 里的值 base64 解不开：{err}")))?;
            let payload = ValuePayload {
                dtype: meta.value.dtype.clone(),
                shape: meta.value.shape.clone(),
                data,
            };
            let put = store
                .put_bundle(&meta, &payload)
                .map_err(|err| Fault::Runtime(format!("写 {file} 失败：{err}")))?;
            println!(
                "{}\tsidecar={}\tvalue={}",
                meta.key, put.sidecar.0, put.value.0
            );
        } else {
            // 不是协议行就按裸 blob 存（值文件、清单文件都走这条）。
            let digest = store
                .put_bytes(&bytes)
                .map_err(|err| Fault::Runtime(format!("写 {file} 失败：{err}")))?;
            println!("{file}\t{}", digest.0);
        }
    }
    Ok(())
}

/// 列快照；给了快照 id 就列那个快照里的量。
fn store_ls(store: &Store, snapshot: Option<&str>) -> Result<(), Fault> {
    match snapshot {
        None => {
            let ids = store
                .list_snapshots()
                .map_err(|err| Fault::Runtime(err.to_string()))?;
            if ids.is_empty() {
                println!("(库里还没有快照：{})", store.root().display());
            }
            for id in ids {
                println!("{id}");
            }
        }
        Some(id) => {
            // 清单按 schema 决定迁移路径（PROTOCOL §2）：v1 的键数组先迁移成
            // {key: digest} 映射；形状仍对不上就点名报错，不当成「没有量」。
            let manifest = store
                .read_manifest_migrated(id)
                .map_err(|err| Fault::Runtime(format!("读快照 {id} 失败：{err}")))?;
            match manifest.get("bundles") {
                Some(Value::Object(map)) => {
                    for (key, digest) in map {
                        println!("{key}\t{}", digest.as_str().unwrap_or(""));
                    }
                }
                Some(other) => {
                    return Err(Fault::Runtime(format!(
                        "快照 {id} 的清单 bundles 不是 {{key: digest}} 映射（实际是 {}）⇒ 格式版本与形状不符",
                        json_kind(other)
                    )));
                }
                None => {
                    return Err(Fault::Runtime(format!(
                        "快照 {id} 的清单没有 bundles 字段 ⇒ 格式版本与形状不符"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// 打印快照清单。
fn store_show(store: &Store, id: &str) -> Result<(), Fault> {
    let manifest = store
        .read_manifest_json(id)
        .map_err(|err| Fault::Runtime(format!("读快照 {id} 失败：{err}")))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).map_err(|err| Fault::Runtime(err.to_string()))?
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 与 atlas-check 的接缝
// ---------------------------------------------------------------------------
// 用的是 atlas-check 的三个公共件：
//   atlas_check::detect_kind(&Value) -> Option<&'static str>   （按 schema 猜产物种类）
//   atlas_check::check_artifact(kind: &str, &Value) -> CheckReport
//   atlas_check::KIND_ANY                                    （认不出时的兜底）
//
// CheckReport 本身就是 PROTOCOL §3 规定的 {ok, checks:[{name,ok,details}]}，
// 所以 CLI 只做「取出来、打印、给退出码」，不重排字段、不重写规则。
//
// **为什么 CLI 不自己判规则**：判据是 atlas-check 的职责；
// CLI 再判一遍就会出现两套结论，闸门就白设了。

// ---------------------------------------------------------------------------
// base64 解码（不引依赖：协议允许的依赖里没有 base64 库）
// ---------------------------------------------------------------------------
/// 解 base64。
///
/// **为什么自己写**：协议只允许 serde / serde_json / thiserror 与三个 atlas crate；
/// 而 worker 吐出来的值是 base64 的原始字节，store 要的是字节本身。
fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    fn symbol(byte: u8) -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(input.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut nbits: u32 = 0;
    for byte in input.bytes() {
        if byte == b'=' || byte == b'\n' || byte == b'\r' {
            continue;
        }
        let value = symbol(byte).ok_or_else(|| format!("非法 base64 字符 {:?}", byte as char))?;
        acc = (acc << 6) | u32::from(value);
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push(((acc >> nbits) & 0xff) as u8);
        }
    }
    Ok(out)
}
