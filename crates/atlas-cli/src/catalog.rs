//! The CLI's one catalog view: the compiled component surface plus the compositions the
//! user approved into `ATLAS_COMPOSITIONS`.
//!
//! A crystallized path stays a proposal until the user writes its normalized definition
//! into that directory — the action half-loop is proposal + user adjudication
//! (`ATLAS.md` §1). Once the file is there, every command that reads the catalog sees the
//! same operation, because there is one catalog per process, not one per command. That is
//! what lets `capability plan`, `capability closure` and `capability audit` treat an
//! approved composition as an ordinary producer.

use crate::capability::worker_inventory::{self, WorkerMetadata};
use crate::{jsonio, Args, Fault};
use atlas_assembly::math_methods::MathMethodManifest;
use atlas_assembly::{
    Catalog, CompositionDefinition, NativeGroupExecutor, NativeGroupSpec, Port, SharedWorkerExecutor,
    WorkerOperationSpec,
};
use std::path::{Path, PathBuf};

/// Environment variable naming the directory of approved composition definitions.
pub(crate) const COMPOSITIONS_ENV: &str = "ATLAS_COMPOSITIONS";

/// Explicit per-process extension. Loading it adds only typed, read-only formula methods.
/// Methods go in before compositions, so an approved definition can use them as steps.
pub(crate) fn method_extension() -> Result<Option<MathMethodManifest>, Fault> {
    method_extension_in(Path::new("."))
}

fn method_extension_in(base: &Path) -> Result<Option<MathMethodManifest>, Fault> {
    std::env::var_os("ATLAS_MATH_METHODS")
        .filter(|p| !p.is_empty())
        .map(|p| jsonio::read_json(base.join(p)))
        .transpose()
}

/// Catalog for this process: compiled components, declared math methods and approved compositions.
pub(crate) fn discover() -> Result<(Catalog, Vec<String>), Fault> {
    let (catalog, approved, _) = discover_with_methods()?;
    Ok((catalog, approved))
}

/// Return the exact method declarations that contributed to this catalog instance.
pub(crate) fn discover_with_methods() -> Result<(Catalog, Vec<String>, Option<MathMethodManifest>), Fault> {
    discover_in(Path::new("."))
}

pub(crate) fn discover_in(base: &Path) -> Result<(Catalog, Vec<String>, Option<MathMethodManifest>), Fault> {
    let mut catalog = Catalog::discover();
    let extension = method_extension_in(base)?;
    if let Some(methods) = &extension {
        atlas_assembly::math_methods::register(&mut catalog, methods).map_err(Fault::Runtime)?;
    }
    let approved = load_approved(&mut catalog, base)?;
    register_native_groups(&mut catalog)?;
    // T2-16：批准组合进目录后重建 inquiry 快照，使 inquiry.plan 与
    // capability plan/audit 对照同一个最终操作面。
    if !approved.is_empty() || extension.is_some() {
        catalog.refresh_inquiry_snapshot();
    }
    Ok((catalog, approved, extension))
}

/// Attach a lazy persistent worker bridge to `catalog` and optionally mount all
/// declared `worker.*` operations discovered via `worker_inventory`.
pub(crate) fn attach_worker_bridge(
    catalog: &mut Catalog,
    store: Option<&Path>,
    task_root: Option<&Path>,
    register_operations: bool,
) -> Result<(), Fault> {
    let executor = crate::worker::lazy_shared_executor(store, task_root);
    catalog.set_worker_bridge(Some(executor.clone()));
    if register_operations {
        register_worker_operations(catalog, executor)?;
    }
    Ok(())
}

/// Register every CLI command group declared in `command_routes.json` as `native.<group>`
/// catalog operations, executing through the same subprocess face as task native steps.
///
/// 登记表就是 PR 入口：新增命令组只改 `command_routes.json` + `main.rs` 分派分支，
/// 目录、coverage、MCP `atlas_invoke` 与任务 `invoke` 步骤自动可达，无需改这里的代码。
pub(crate) fn register_native_groups(catalog: &mut Catalog) -> Result<(), Fault> {
    if catalog.operation("native.check").is_some() {
        return Ok(());
    }
    let routes: serde_json::Value =
        serde_json::from_str(crate::agent::task::worker_step::ROUTES)
            .map_err(|error| Fault::Runtime(format!("command_routes.json 无法解析：{error}")))?;
    let mut specs = Vec::new();
    if let Some(groups) = routes["routes"].as_object() {
        for (group, row) in groups {
            if matches!(group.as_str(), "agent" | "workspace" | "worker") {
                continue;
            }
            let consumer = row["consumer"].as_str().unwrap_or("");
            let agent_access = row["agent_access"].as_str().unwrap_or("");
            specs.push(NativeGroupSpec {
                id: format!("native.{group}"),
                group: group.clone(),
                description: format!("CLI 命令组 {group}（{consumer}）：{agent_access}"),
                agent_access: agent_access.to_string(),
            });
        }
    }
    let executor: NativeGroupExecutor =
        std::sync::Arc::new(|invocation| run_native_group(&invocation.group, &invocation.argv));
    catalog
        .register_native_groups(specs, executor)
        .map_err(Fault::Runtime)
}

fn run_native_group(group: &str, argv: &[String]) -> Result<serde_json::Value, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    const CAP: usize = 1 << 20;
    const MAX_DEPTH: u32 = 4;
    const TIMEOUT: Duration = Duration::from_secs(120);
    // Nested native groups are counted by this process itself: the variable is absent
    // when the group is not nested, which is a real state and not an unknown one. A
    // value that is present but unreadable would silently restart the nesting count
    // and switch the guard off, so it is reported instead of being folded to 0.
    let depth = match std::env::var("ATLAS_NATIVE_DEPTH") {
        Ok(raw) => raw.trim().parse::<u32>().map_err(|error| {
            format!(
                "ATLAS_NATIVE_DEPTH={raw:?} 不是合法的嵌套层数（无法判定是否超过 {MAX_DEPTH} 层）：{error}"
            )
        })?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("ATLAS_NATIVE_DEPTH 不是合法文本（无法判定嵌套层数）".to_string())
        }
    };
    if depth >= MAX_DEPTH {
        return Err(format!(
            "native 组嵌套超过 {MAX_DEPTH} 层：{group}（可能经 native.component 递归）"
        ));
    }
    let exe = crate::worker::running_atlas().map_err(|error| error.to_string())?;
    let mut child = Command::new(exe)
        .arg(group)
        .args(argv)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("ATLAS_NATIVE_DEPTH", (depth + 1).to_string())
        .spawn()
        .map_err(|error| format!("启动 atlas {group} 失败：{error}"))?;
    let mut stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| format!("atlas {group} 没有 stdout 管道"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| format!("atlas {group} 没有 stderr 管道"))?;
    let stdout_thread = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut bytes);
        bytes
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut bytes);
        bytes
    });
    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        match child.try_wait().map_err(|error| format!("等待 atlas {group} 失败：{error}"))? {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return Err(format!("atlas {group} 超过 {} 秒未完成", TIMEOUT.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(25)),
        }
    };
    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    let exit = status.code().unwrap_or(-1);
    if exit != 0 {
        let tail = if stderr.trim().is_empty() {
            stdout.as_ref()
        } else {
            stderr.as_ref()
        };
        let mut reason = tail.chars().take(2000).collect::<String>();
        if tail.chars().count() > 2000 {
            reason.push('…');
        }
        return Err(format!("atlas {group} 退出状态 {exit}：{reason}"));
    }
    let mut stdout_text = stdout.chars().take(CAP).collect::<String>();
    if stdout.chars().count() > CAP {
        stdout_text.push_str("…（截断）");
    }
    let mut stderr_text = stderr.chars().take(CAP).collect::<String>();
    if stderr.chars().count() > CAP {
        stderr_text.push_str("…（截断）");
    }
    let mut value = serde_json::json!({
        "group": group,
        "argv": argv,
        "exit": exit,
        "stdout": stdout_text,
        "stderr": stderr_text,
    });
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&stdout_text) {
        value["stdout_json"] = parsed;
    }
    Ok(value)
}

/// Discover Python Worker operations (`operation_index` + `mode_index`) and register
/// those declaring typed `operation_ports` into `catalog` under component `worker`.
pub(crate) fn register_worker_operations(
    catalog: &mut Catalog,
    executor: SharedWorkerExecutor,
) -> Result<(), Fault> {
    let empty_args = Args::parse(&[], &[])?;
    let done = worker_inventory::load(&empty_args)?;
    let mut rows = WorkerMetadata::from_index(&done)?;
    if let Some(modes) = done.get("mode_index") {
        // 一行解析失败不是「没有这一行」：坏行必须带着行 id 报出来，否则目录会
        // 静默少一个 worker operation。这里复用 operation_index 的逐行校验。
        let index = serde_json::json!({"operation_index": modes});
        let parsed = WorkerMetadata::from_index(&index)
            .map_err(|error| Fault::Runtime(format!("Worker mode_index 无效：{error}")))?;
        rows.extend(parsed);
    }
    let mut specs = Vec::new();
    for meta in rows {
        let Some(ports) = &meta.ports else {
            continue;
        };
        let Some(output_schema) = ports.output.as_deref().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        let id = match &meta.mode {
            Some(mode) => format!("worker.{}.{}", meta.name, mode),
            None => format!("worker.{}", meta.name),
        };
        if catalog.operation(&id).is_some() {
            continue;
        }
        let effect = meta.effect.as_deref().unwrap_or("read");
        let read_only = matches!(effect, "read" | "pure");
        let deterministic = effect == "pure" && meta.name != "derive_program";
        let mut inputs: Vec<Port> = ports
            .inputs
            .iter()
            .map(|(name, spec)| Port {
                name: name.clone(),
                schema: spec.schema.clone(),
                description: format!("worker input `{name}`"),
                required: spec.required,
            })
            .collect();
        if inputs.is_empty() {
            inputs.push(Port {
                name: "request".into(),
                schema: atlas_assembly::SCHEMA_VALUE_JSON.into(),
                description: "Worker JSON request fields".into(),
                required: false,
            });
        }
        // A declared human sentence wins; without one the goal phrases are the description.
        let description = match meta
            .description
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            Some(text) => text.to_string(),
            None if !meta.goals.is_empty() => meta.goals.join("；"),
            None => format!("Python Worker `{}`", meta.name),
        };
        // The counterexample boundary has no field of its own in the operation spec, so it
        // rides along with the description: the caller reads the limit next to the promise.
        let description = match meta
            .when_not
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            Some(limit) => format!("{description}｜不适用于：{limit}"),
            None => description,
        };
        let missing = if meta.status == "ready" || (meta.status == "declared" && meta.installed_contract == Some(true)) {
            meta.blocked.clone()
        } else {
            Some(meta.blocked.clone().unwrap_or_else(|| format!("worker status `{}`", meta.status)))
        };
        specs.push(WorkerOperationSpec {
            id,
            worker_op: meta.name.clone(),
            fixed_request: meta.request.into_iter().collect(),
            inputs,
            output_schema: output_schema.to_string(),
            description,
            read_only,
            deterministic,
            missing,
        });
    }
    catalog
        .register_worker_operations(specs, executor)
        .map_err(Fault::Runtime)
}

pub(crate) fn check_context(
    catalog: &Catalog,
    approved_ids: &[String],
) -> Result<atlas_check::CatalogContext, Fault> {
    let operations = crate::capability::operation_specs(catalog)?;
    let mut ids = approved_ids.to_vec();
    ids.sort();
    ids.dedup();
    let definitions = catalog.compositions();
    let mut registered_ids = definitions.iter().map(|item| item.id.clone()).collect::<Vec<_>>();
    registered_ids.sort();
    if ids != registered_ids {
        return Err(Fault::Runtime(
            "ATLAS_COMPOSITIONS ids 与当前 Catalog composition 集合不一致".into(),
        ));
    }
    Ok(atlas_check::CatalogContext::new(
        catalog.manifest(),
        definitions,
        operations,
    ))
}

/// Register every `*.json` definition in `ATLAS_COMPOSITIONS`, in file-name order.
///
/// A definition that fails the composition static checks is a hard error, not a skip:
/// Atlas does not quietly drop something the user asked to register, and it does not
/// plan against a surface that is not the one the user declared.
fn load_approved(catalog: &mut Catalog, base: &Path) -> Result<Vec<String>, Fault> {
    let Some(raw) = std::env::var_os(COMPOSITIONS_ENV) else {
        return Ok(Vec::new());
    };
    let dir = Path::new(&raw);
    if dir.as_os_str().is_empty() {
        return Ok(Vec::new());
    }
    let dir = base.join(dir);
    let entries = std::fs::read_dir(&dir).map_err(|error| {
        Fault::Usage(format!(
            "读 {COMPOSITIONS_ENV}=`{}` 失败：{error}",
            dir.display()
        ))
    })?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|item| item.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
        .collect();
    files.sort();
    let mut approved = Vec::new();
    for path in files {
        let definition: CompositionDefinition = jsonio::read_json(&path)?;
        let id = definition.id.clone();
        catalog
            .register_composition(definition)
            .map_err(|errors| {
                Fault::Runtime(format!(
                    "已批准组合 `{id}`（{}）在当前 catalog 上注册失败：{}",
                    path.display(),
                    errors.join("；")
                ))
            })?;
        approved.push(id);
    }
    Ok(approved)
}
