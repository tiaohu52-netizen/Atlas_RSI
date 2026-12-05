use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;

use atlas_core::{worker_protocol_version, WorkerResponse};
use atlas_space::geometry::{InterventionGeometry, InterventionPlan, SCHEMA_INTERVENTION_PLAN};

use crate::{Args, Fault};

pub(crate) mod resident;
pub(crate) use resident::{lazy_shared_executor, WorkerSession};

/// 用法：帮助是开关，不需要值。
const USAGE: &str = "\
用法：
  atlas worker (--request '<json>' | --request-file <文件>) [--rows <行集>] [--rowset <名>] [--device <dev>]
               [--n N] [--cut N]
        把一条 PROTOCOL §1.1 请求转给 Python worker，并把响应原样透传出来
  atlas worker resolve --geometry <几何.json> --primitive '<原语 json>' [--out <计划.json>]
        把实验级 ablate 目标解析成执行级 (module, slice, where)；
        几何来自 `atlas model geometry`，缺失字段明确报错，不猜宽度
";

// ---------------------------------------------------------------------------
// atlas worker
// ---------------------------------------------------------------------------
/// 把一条请求转给 Python worker，响应原样透传。
///
/// **为什么 Rust 不自己解析 NDJSON**：worker 的响应里有 base64 的值，
/// CLI 只需要「把行原样送出去」；解析它等于在 CLI 里复制一份协议实现，
/// 两份实现迟早分叉。这里只做一件事：判断这轮是「done 收尾」还是「出错」，
/// 好把退出码给对。
pub(crate) fn cmd_worker(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &[])?;
    if args.positional.first().map(String::as_str) == Some("resolve") {
        return resolve_interventions(&args);
    }
    let doc: Value = match (args.flag("request"), args.flag("request-file")) {
        (Some(request), None) => serde_json::from_str(request)
            .map_err(|err| Fault::Usage(format!("--request 不是合法 JSON：{err}")))?,
        (None, Some(path)) => crate::jsonio::read_json(path)?,
        _ => {
            return Err(Fault::Usage(
                "指定 --request 或 --request-file 中的一种".into(),
            ));
        }
    };
    execute(&args, &doc, io::stdout().lock(), Stdio::inherit()).map(|_| ())
}

pub(crate) fn execute(
    args: &Args,
    request: &Value,
    output: impl Write,
    stderr: Stdio,
) -> Result<Option<i64>, Fault> {
    execute_in(args, request, output, stderr, None)
}

pub(crate) fn execute_in(
    args: &Args,
    request: &Value,
    output: impl Write,
    stderr: Stdio,
    task_root: Option<&std::path::Path>,
) -> Result<Option<i64>, Fault> {
    if !request.is_object() {
        return Err(Fault::Usage("worker 请求必须是 JSON 对象".into()));
    }
    if request.get("op").and_then(Value::as_str) == Some("live") {
        return Err(Fault::Usage(
            "在线生成需要驻留 Worker。请连接 Atlas 工作台并使用 atlas agent live 发送会话请求"
                .into(),
        ));
    }

    let script = locate_worker(args.flag("worker"))?;
    let python = python_command(args.flag("python"));

    let mut cmd = Command::new(&python);
    cmd.arg(&script);
    attach_runtime_flags(&mut cmd, args);
    configure_worker_environment(&mut cmd)?;

    let child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr)
        .spawn()
        .map_err(|err| {
            Fault::Runtime(format!(
                "起不来 worker（{python} {}）：{err}",
                script.display()
            ))
        })?;

    let pumped = pump_worker_to(child, &request.to_string(), output, task_root)?;
    if pumped.exit != 0 {
        return Err(Fault::Runtime(format!("worker 退出码 {}", pumped.exit)));
    }
    if let Some(problem) = pumped.broken {
        return Err(Fault::Runtime(format!(
            "worker 输出有一行不符合协议 §1.2：{problem}"
        )));
    }
    if pumped.error {
        return Err(Fault::Runtime("worker 回了 error 行".to_string()));
    }
    if !pumped.done {
        return Err(Fault::Runtime("worker 没有回 done 行".to_string()));
    }
    Ok(pumped.command_exit)
}

/// Resolve experiment-level interventions against an exported geometry.
fn resolve_interventions(args: &Args) -> Result<(), Fault> {
    let geometry_path = args
        .flag("geometry")
        .ok_or_else(|| Fault::Usage("缺 --geometry <几何.json>".to_string()))?;
    let primitive_json = args
        .flag("primitive")
        .ok_or_else(|| Fault::Usage("缺 --primitive '<原语 json>'".to_string()))?;
    let bytes = std::fs::read(geometry_path)
        .map_err(|error| Fault::Runtime(format!("读取 {geometry_path}：{error}")))?;
    let geometry: InterventionGeometry = serde_json::from_slice(&bytes)
        .map_err(|error| Fault::Usage(format!("{geometry_path} 不符合干预几何契约：{error}")))?;
    let geometry_errors = geometry.validate();
    if !geometry_errors.is_empty() {
        return Err(Fault::Usage(format!(
            "干预几何不合约：{}",
            geometry_errors.join("；")
        )));
    }
    let primitive: atlas_explore::Primitive = serde_json::from_str(primitive_json)
        .map_err(|error| Fault::Usage(format!("--primitive 不是合法原语：{error}")))?;
    let catalog = atlas_explore::TargetCatalog::from_geometry(geometry.clone());
    let primitives = catalog
        .resolve_interventions(&primitive)
        .map_err(|error| Fault::Usage(error.to_string()))?;
    let plan = InterventionPlan {
        schema: SCHEMA_INTERVENTION_PLAN.into(),
        model: geometry.model.clone(),
        primitives,
        source_geometry: Some(geometry_path.to_string()),
    };
    let plan_errors = plan.validate();
    if !plan_errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "生成的干预计划不合约：{}",
            plan_errors.join("；")
        )));
    }
    let text = serde_json::to_string_pretty(&plan)
        .map_err(|error| Fault::Runtime(format!("序列化干预计划：{error}")))?;
    match args.flag("out") {
        Some(path) => std::fs::write(Path::new(path), text.as_bytes())
            .map_err(|error| Fault::Runtime(format!("写入 {path}：{error}"))),
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

/// 行集与设备这类东西属于「worker 的运行环境」，不在请求里 ⇒ 用命令行透传。
///
/// 这一份只有一处：`atlas worker` 与 `atlas model` 都调它。两处各抄一遍旗标清单，
/// 早晚会有一份漏掉某个旗标而请求照发不误（那类漂移表现为「后端拿到默认值」，
/// 而没人会把它当成缺输入）。
pub(crate) fn attach_runtime_flags(cmd: &mut Command, args: &Args) {
    // The worker pipes carry UTF-8 JSON on every host, regardless of the console code page.
    cmd.env("PYTHONIOENCODING", "utf-8");
    for (flag, value) in [
        ("rows", args.flag("rows")),
        ("rowset", args.flag("rowset")),
        ("template", args.flag("template")),
        ("tokenizer", args.flag("tokenizer")),
        ("device", args.flag("device")),
        ("n", args.flag("n")),
        ("cut", args.flag("cut")),
        ("seg-names", args.flag("seg-names")),
    ] {
        if let Some(v) = value {
            cmd.arg(format!("--{flag}")).arg(v);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeSource {
    Explicit,
    Environment,
    Packaged,
    Workspace,
    Path,
}

impl RuntimeSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Environment => "environment",
            Self::Packaged => "packaged",
            Self::Workspace => "workspace",
            Self::Path => "path",
        }
    }
}

#[derive(Debug)]
pub(crate) struct RuntimePath {
    pub(crate) path: PathBuf,
    pub(crate) source: RuntimeSource,
}

#[derive(Debug)]
pub(crate) struct PythonResolution {
    pub(crate) command: String,
    pub(crate) source: RuntimeSource,
}

pub(crate) fn packaged_runtime() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let package = exe.parent()?;
    let runtime = package.join("runtime");
    if runtime.join("python").join("atlas_worker.py").is_file()
        && runtime.join("atlas_runtime").join("__init__.py").is_file()
    {
        return Some(runtime);
    }
    // A damaged installation still owns its runtime; don't substitute another checkout.
    #[derive(serde::Deserialize)]
    struct Package {
        format: String,
    }
    let manifest = std::fs::File::open(package.join("package.json")).ok()?;
    let metadata: Package = serde_json::from_reader(BufReader::new(manifest)).ok()?;
    (metadata.format == "atlas-agent-package").then_some(runtime)
}

pub(crate) fn runtime_root() -> Result<RuntimePath, Fault> {
    if let Some(path) = packaged_runtime() {
        return Ok(RuntimePath {
            path,
            source: RuntimeSource::Packaged,
        });
    }
    let cwd = std::env::current_dir().map_err(|err| Fault::Runtime(err.to_string()))?;
    if let Some(root) = std::env::var_os("ATLAS_ROOT") {
        if root.is_empty() || !cwd.join(&root).is_dir() {
            return Err(Fault::Runtime(format!(
                "ATLAS_ROOT 未指向可用的 Atlas 源码目录：{root:?}"
            )));
        }
        return Ok(RuntimePath {
            path: cwd.join(root),
            source: RuntimeSource::Workspace,
        });
    }
    let is_checkout = |dir: &Path| dir.join("ATLAS.md").is_file() && dir.join("Cargo.toml").is_file();
    if let Some(root) = cwd.ancestors().find(|dir| is_checkout(dir)) {
        return Ok(RuntimePath {
            path: root.to_owned(),
            source: RuntimeSource::Workspace,
        });
    }
    let nested = cwd.join("atlas_unified");
    if is_checkout(&nested) {
        return Ok(RuntimePath {
            path: nested,
            source: RuntimeSource::Workspace,
        });
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.ancestors().find(|dir| is_checkout(dir)) {
            return Ok(RuntimePath {
                path: root.to_owned(),
                source: RuntimeSource::Workspace,
            });
        }
    }
    Err(Fault::Runtime(
        "缺少 Atlas 运行时。请从 Atlas 源码目录启动、设置 ATLAS_ROOT，或使用含 runtime/ 的发行目录"
            .into(),
    ))
}

/// Python：显式 --python → ATLAS_PYTHON → 当前发行包或源码工作区的解释器 → PATH。
pub(crate) fn resolve_python(explicit: Option<&str>) -> PythonResolution {
    if let Some(explicit) = explicit {
        return PythonResolution {
            command: explicit.to_string(),
            source: RuntimeSource::Explicit,
        };
    }
    if let Some(raw) = std::env::var_os("ATLAS_PYTHON") {
        return PythonResolution {
            command: PathBuf::from(raw).to_string_lossy().into_owned(),
            source: RuntimeSource::Environment,
        };
    }
    if let Ok(runtime) = runtime_root() {
        let packaged = runtime.source == RuntimeSource::Packaged;
        let home = runtime
            .path
            .join(if packaged { "python-home" } else { ".venv" });
        let names: &[&str] = match (cfg!(windows), packaged) {
            (true, true) => &["python.exe"],
            (true, false) => &["Scripts/python.exe"],
            (false, _) => &["bin/python", "bin/python3"],
        };
        for name in names {
            let path = home.join(name);
            if path.is_file() {
                return PythonResolution {
                    command: path.to_string_lossy().into_owned(),
                    source: runtime.source,
                };
            }
        }
    }
    PythonResolution {
        command: if cfg!(windows) {
            "python".into()
        } else {
            "python3".into()
        },
        source: RuntimeSource::Path,
    }
}

pub(crate) fn python_command(explicit: Option<&str>) -> String {
    resolve_python(explicit).command
}

/// A live runner may outlast a binary update. Linux procfs keeps the running image addressable
/// for its children even after the installed filename has been replaced.
pub(crate) fn running_atlas() -> io::Result<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let image = PathBuf::from(format!("/proc/{}/exe", std::process::id()));
        if image.is_file() {
            return Ok(image);
        }
    }
    std::env::current_exe()
}

/// The canonical absolute path of this binary -- what a child process must receive as
/// ATLAS_BIN.
///
/// Why not /proc/<pid>/exe: that is a live-process handle. It resolves only while this
/// process is alive and it disappears with it, so a child that kept it cannot call back
/// afterwards. A callback path has to be a real path: absolute, canonical, and still
/// there after this process exits.
///
/// running_atlas keeps the opposite semantics on purpose (a live runner may outlast a
/// binary update); the two must not be mixed.
pub(crate) fn atlas_callback_binary() -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    // canonicalize resolves symlinks and makes the path absolute. On Windows it also
    // answers a verbatim path; that form still resolves and still executes.
    Ok(std::fs::canonicalize(&exe).unwrap_or(exe))
}

/// Worker 内部的 Rust 求值回到当前 Atlas，不依赖工作目录里的 target/debug/atlas。
pub(crate) fn configure_worker_environment(command: &mut Command) -> Result<(), Fault> {
    let cwd = std::env::current_dir().map_err(|e| Fault::Runtime(e.to_string()))?;
    let work = crate::agent::work_root(&cwd);
    let scratch = std::env::var_os("ATLAS_TMPDIR")
        .filter(|p| !p.is_empty())
        .map_or_else(|| work.join("tmp"), |p| cwd.join(p));
    std::fs::create_dir_all(&scratch).map_err(|e| {
        Fault::Runtime(format!(
            "无法使用 Atlas 临时目录 {}：{e}。可设置 ATLAS_WORK 或 ATLAS_TMPDIR。",
            scratch.display()
        ))
    })?;
    for key in ["TEMP", "TMP", "TMPDIR"] {
        command.env(key, &scratch);
    }
    command.env("ATLAS_WORK", &work);
    command.env("ATLAS_WORKSPACE", &cwd);
    // ATLAS_BIN is the callback path handed to child processes: it must still resolve
    // and be executable after this process exits. /proc/<pid>/exe is a live-process
    // handle and dies with the parent, so it cannot be the callback path.
    if let Ok(exe) = atlas_callback_binary() {
        command.env("ATLAS_BIN", exe);
    }
    command.env("PYTHONDONTWRITEBYTECODE", "1");
    Ok(())
}

/// 一条请求跑完后的收尾事实（协议 §1.2）。
pub(crate) struct Pumped {
    /// 见到 `done` 行（= worker 正常收尾）。
    pub done: bool,
    /// 见到 `error` 行（= 这一轮出错了）。
    pub error: bool,
    /// 有一行不符合协议形状；留下那一行的开头，不静默跳过。
    pub broken: Option<String>,
    /// worker 进程的退出码。
    pub exit: i64,
    /// `op=command` 在 done 行里带回来的**那条命令**的退出码语义（0/1/2）。
    /// 其它 op 没有这个键 ⇒ `None`（缺就是缺，不当成 0）。
    pub command_exit: Option<i64>,
}

/// 请求未声明 `version` 时补当前线格式版本；非对象请求原样透传，让 worker 报真实错误。
pub(super) fn stamp_protocol_version(request: &str) -> String {
    let Ok(Value::Object(mut doc)) = serde_json::from_str::<Value>(request) else {
        return request.to_string();
    };
    if !doc.contains_key("version") {
        doc.insert("version".into(), Value::from(worker_protocol_version()));
    }
    Value::Object(doc).to_string()
}

pub(super) struct LineTracker<'a> {
    requested_version: Option<String>,
    monitor: Option<crate::agent::telemetry::GenerationRelay>,
    pub(super) done: bool,
    pub(super) error: bool,
    pub(super) broken: Option<String>,
    pub(super) command_exit: Option<i64>,
    _phantom: std::marker::PhantomData<&'a ()>,
}

impl<'a> LineTracker<'a> {
    pub(super) fn new(request: &str, task_root: Option<&'a Path>) -> Self {
        let document = serde_json::from_str::<Value>(request).ok();
        let monitor = document
            .as_ref()
            .and_then(|doc| crate::agent::telemetry::GenerationRelay::start(doc, task_root));
        let requested_version = document.as_ref().and_then(|doc| {
            doc.get("version")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
        Self {
            requested_version,
            monitor,
            done: false,
            error: false,
            broken: None,
            command_exit: None,
            _phantom: std::marker::PhantomData,
        }
    }

    pub(super) fn observe(&mut self, line: &str) {
        match serde_json::from_str::<WorkerResponse>(line) {
            Ok(response) => {
                if let Some(expected) = self.requested_version.as_deref() {
                    if let Some(refs) = response.stream_refs() {
                        let actual = refs.version.as_deref();
                        if actual != Some(expected) && self.broken.is_none() {
                            let head: String = line.chars().take(200).collect();
                            self.broken = Some(format!(
                                "worker 响应版本 {} 与请求版本 {expected} 不一致（这一行：{head}）",
                                actual.unwrap_or("<缺省>")
                            ));
                        }
                    }
                }
                if self.broken.is_none() {
                    if let Some(watcher) = self.monitor.as_mut() {
                        watcher.observe(line);
                    }
                }
                match &response {
                    WorkerResponse::Done(_) => {
                        self.done = true;
                        self.command_exit = serde_json::from_str::<Value>(line)
                            .ok()
                            .and_then(|doc| {
                                doc.get("done")
                                    .and_then(|done| done.get("exit_code"))
                                    .and_then(Value::as_i64)
                            })
                            .filter(|code| *code != 0);
                    }
                    WorkerResponse::Error(_) => self.error = true,
                    WorkerResponse::Bundle(_) | WorkerResponse::Observe(_) => {}
                }
            }
            Err(err) => {
                if self.broken.is_none() {
                    let head: String = line.chars().take(200).collect();
                    self.broken = Some(format!("{err}（这一行：{head}）"));
                }
            }
        }
    }
}

/// 把一条请求写给 worker、逐行透传响应、回收进程退出码。
///
/// **为什么 `atlas worker` 与 `atlas model` 共用这一份**：四种响应行形状、
/// 「破协议行必须报错而不是当噪声」、「没 done 不算收尾」、退出码的取法，
/// 这些只该有一处实现；两处各写一遍迟早分叉。
pub(crate) fn pump_worker(child: std::process::Child, request: &str) -> Result<Pumped, Fault> {
    pump_worker_to(child, request, io::stdout().lock(), None)
}

pub(crate) fn pump_worker_to(
    mut child: std::process::Child,
    request: &str,
    mut output: impl Write,
    task_root: Option<&std::path::Path>,
) -> Result<Pumped, Fault> {
    let request = stamp_protocol_version(request);
    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| Fault::Runtime("拿不到 worker 的 stdin".to_string()))?;
        stdin
            .write_all(request.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|err| Fault::Runtime(format!("写请求给 worker 失败：{err}")))?;
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| Fault::Runtime("拿不到 worker 的 stdout".to_string()))?;
    let mut tracker = LineTracker::new(&request, task_root);
    for line in BufReader::new(stdout).lines() {
        let line = line.map_err(|err| Fault::Runtime(format!("读 worker 输出失败：{err}")))?;
        if line.trim().is_empty() {
            continue;
        }
        tracker.observe(&line);
        writeln!(output, "{line}")
            .and_then(|()| output.flush())
            .map_err(|err| Fault::Runtime(format!("写 worker 响应失败：{err}")))?;
    }
    let status = child
        .wait()
        .map_err(|err| Fault::Runtime(format!("等 worker 结束失败：{err}")))?;
    let exit = i64::from(
        status
            .code()
            .unwrap_or(if status.success() { 0 } else { -1 }),
    );
    Ok(Pumped {
        done: tracker.done,
        error: tracker.error,
        broken: tracker.broken,
        exit,
        command_exit: tracker.command_exit,
    })
}

/// Worker：显式覆盖 → 可执行文件旁的发行资源 → 源码工作区。
pub(crate) fn resolve_worker(explicit: Option<&str>) -> Result<RuntimePath, Fault> {
    let override_path = explicit
        .map(|path| (PathBuf::from(path), RuntimeSource::Explicit, "--worker"))
        .or_else(|| {
            std::env::var_os("ATLAS_WORKER").map(|path| {
                (
                    PathBuf::from(path),
                    RuntimeSource::Environment,
                    "ATLAS_WORKER",
                )
            })
        });
    if let Some((path, source, option)) = override_path {
        if !path.is_file() {
            return Err(Fault::Runtime(format!(
                "{option} 指定的 Worker 脚本不存在或不是文件：{}",
                path.display()
            )));
        }
        return Ok(RuntimePath { path, source });
    }
    let root = runtime_root()?;
    if root.source == RuntimeSource::Packaged {
        let module = root.path.join("atlas_runtime").join("__init__.py");
        if !module.is_file() {
            return Err(Fault::Runtime(format!(
                "Atlas 发行目录缺少 {}",
                module.display()
            )));
        }
    }
    let path = root.path.join("python").join("atlas_worker.py");
    if !path.is_file() {
        return Err(Fault::Runtime(format!(
            "Atlas 运行时缺少 {}；可用 --worker 或 ATLAS_WORKER 显式指定",
            path.display()
        )));
    }
    Ok(RuntimePath {
        path,
        source: root.source,
    })
}

pub(crate) fn locate_worker(explicit: Option<&str>) -> Result<PathBuf, Fault> {
    resolve_worker(explicit).map(|resolved| resolved.path)
}

#[cfg(test)]
mod runtime_tests {
    use super::*;

    #[test]
    fn worker_callback_is_the_running_atlas_binary() {
        let mut command = Command::new("unused");
        configure_worker_environment(&mut command).unwrap();
        let expected = std::env::current_exe().unwrap();
        let actual = command
            .get_envs()
            .find(|(key, _)| *key == "ATLAS_BIN")
            .and_then(|(_, value)| value)
            .expect("worker 必须拿到 ATLAS_BIN");
        assert_eq!(
            std::fs::canonicalize(actual).unwrap(),
            std::fs::canonicalize(expected).unwrap()
        );
        assert!(
            command
                .get_envs()
                .any(|(key, value)| key == "PYTHONDONTWRITEBYTECODE"
                    && value == Some(std::ffi::OsStr::new("1")))
        );
    }
}
