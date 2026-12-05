//! Native task commands for researchers and external programs.

mod compile;
pub(crate) mod environment;
mod focus;
mod evolution;
mod desktop;
mod hooks;
mod live;
mod local_host;
mod research;
mod run;
mod serve;
pub(crate) mod task;
pub(crate) mod telemetry;
mod validate;
mod view;
mod watch;

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::PathBuf;

use atlas_assembly::{InputValue, Invocation, TypedValue};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{jsonio, Args, Fault};
use task::{runtime, Action, StepRequest, Task, TaskRequest, Tasks, REQUEST_SCHEMA};

const USAGE: &str = "\
用法：
  atlas agent guide [--json]                        查看核心路线、可靠性规则与常用 CLI/MCP 模板速查表
  atlas agent compile --goal <问题> [--evidence P0..P4] [--budget N] [--out <任务.json>]
                                                    将研究目标编译为经 validate 验票的可执行任务 JSON
  atlas agent environment [--json]                  查看原生运行时、MCP 和参数编程入口
  atlas agent validate <任务.json|->                只验证声明式程序，不创建任务或执行步骤
  atlas agent research <研究.json|->                按目标选择工具，执行并保存研究证据
  atlas agent research --goal <研究问题>             从当前研究对象、驻留会话或已有观测选路，并返回研究结果
  atlas agent derive --goal <研究问题>               查看同一目标的计划和缺项；可用 --context <文件> 选择研究环境
  atlas agent focus [--model <模型> --frame <输入文件|->] [--device <设备>]   设置或查看当前研究对象
  atlas agent derive <研究.json|-> [--json]         按结果反查观测及计算，返回可执行任务和未接通的目标
  atlas agent research --model <模型> [--trials N]  从可读取的权重或输入输出自主安排实验
  atlas agent evolve <轮次.json|->                  在指定会话按预算试算、独立核验并采用候选权重
  atlas agent live <会话请求.json|->                在本机工作台上逐 token 生成和编辑参数
  atlas agent narrate <卡片.json|-> [--evidence <证据文件>] [--json]
                                                   校验叙述卡；提供证据时由宿主核对字节后送入时间线
  atlas agent create <任务.json|->                 保存目标、预算和可选的初始步骤
  atlas agent create <请求.json|-> --operation <操作> --id <任务> --goal <目标> --budget N
                                                   用单输入组件的现有请求创建任务
  atlas agent queue <任务> <步骤.json|->           增加一步，原有记录可供这一步使用
  atlas agent run <任务> [--next|--step <步骤>] [--background] [--resume] [--parallel N]
                                                   执行队列；--next 执行一步；--resume 重排中断步骤；--parallel N 并行独立步骤
  atlas agent watch <任务> [--follow] [--cursor-file <文件>] [--interval 毫秒] [--timeout 毫秒]
                                                   只读尾随任务状态与 hook 事件流（NDJSON）
  atlas agent retry <任务> <步骤> [--with <步骤.json|->]
                                                   重新排入失败或中断的步骤
  atlas agent pause|resume <任务>                  暂停或恢复后续步骤
  atlas agent list                                 列出任务和预算
  atlas agent show <任务>                          查看请求、执行记录和缺失证据
  atlas agent result <任务> <步骤> [--attempt N] [--stderr]
                                                   读取指定执行记录的原始输出
  atlas agent result <任务> <步骤> --value [--out <产物.json>]
                                                   导出组件计算得到的值
  atlas agent view [--port N]                      打开原生模型动态窗口（同 atlas workspace）
  atlas workspace --headless [--port N]            在本机只运行 Agent 与驻留模型宿主
  atlas workspace --stop-if-idle                   在没有模型会话或运行任务时关闭宿主
  atlas agent coverage --json                      查看可调用与可自动规划的计算和依赖
  atlas agent serve                               为外部 Agent 提供 MCP 标准输入输出

  --root <目录>   指定任务目录。默认位置可从 atlas agent environment --json 的 task_root 读取
  --json          返回结构化状态，供脚本和 Agent 直接读取
  任务 JSON 的 solve 可给出已有值、目标类型和搜索预算，由 Atlas 选择计算路径。
  组件调用使用 atlas component catalog 中的操作。文件格式见 docs/AGENT_ENVIRONMENT.md。
";

fn workspace_path(cwd: &std::path::Path) -> PathBuf {
    std::env::var_os("ATLAS_ROOT")
        .filter(|root| !root.is_empty())
        .map_or_else(|| cwd.to_path_buf(), |root| cwd.join(root))
}

pub(crate) fn work_root(cwd: &std::path::Path) -> PathBuf {
    if let Some(work) = std::env::var_os("ATLAS_WORK").filter(|path| !path.is_empty()) {
        return cwd.join(work);
    }
    if let Some(root) = std::env::var_os("ATLAS_ROOT").filter(|path| !path.is_empty()) {
        return cwd.join(root).join("work");
    }
    #[cfg(windows)]
    if let Some(runtime) = crate::worker::packaged_runtime() {
        if let Some(package) = runtime.parent() {
            return package.join("work");
        }
    }
    cwd.ancestors().find(|dir| dir.join("ATLAS.md").is_file() && dir.join("Cargo.toml").is_file())
        .unwrap_or(cwd).join("work")
}

pub(crate) fn task_root(cwd: &std::path::Path, explicit: Option<&str>) -> PathBuf {
    explicit.map_or_else(|| work_root(cwd).join("agent"), |root| cwd.join(root))
}

pub(crate) fn cmd_agent(argv: &[String]) -> Result<(), Fault> {
    let split = argv
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(argv.len());
    let options = &argv[..split];
    // 三种帮助写法（`--help` / `-h` / `help`）等价，且不要求出现在第一个位置；
    // 规则与 `args::print_help` 一致，`--` 之后的参数不算帮助请求。
    if options.is_empty() || crate::args::print_help(USAGE, options) {
        return Ok(());
    }
    let mut args = Args::parse(options, &["json", "background", "next", "resume", "follow", "stderr", "value", "headless", "desktop-owned", "stop-if-idle"])?;
    if split < argv.len() {
        args.positional.extend_from_slice(&argv[split + 1..]);
    }
    let cwd = std::env::current_dir().map_err(runtime)?;
    let workspace = workspace_path(&cwd);
    if let Some(out) = args.flags.get_mut("out") {
        *out = cwd.join(&*out).to_string_lossy().into_owned();
    }
    let command = args.at(0, "子命令")?;
    let tasks = Tasks { root: task_root(&cwd, args.flag("root")) };
    let id = || args.at(1, "任务 id");
    let task = match command {
        "focus" => return focus::run(&args,&cwd),
        "compile" => return compile::run(&args, &workspace),
        "guide" => return environment::guide(&args, &tasks, &workspace),
        "environment" => return environment::run(&args, &tasks, &workspace),
        "coverage" => return jsonio::emit(&args, &serve::tools::coverage(&tasks, &workspace)?),
        "validate" => {
            let request: TaskRequest = read_request(args.at(1, "任务文件")?)?;
            let report = validate::report(&request)?;
            let valid = report["valid"] == true;
            jsonio::emit(&args, &report)?;
            return if valid {
                Ok(())
            } else {
                Err(Fault::Usage("任务程序未通过验证；请按 issues 修正".into()))
            };
        }
        "create" => tasks.create(create_request(&args, args.at(1, "请求文件")?)?)?,
        "derive" => {
            if args.positional.len()>1 && args.flag("goal").is_some(){
                return Err(Fault::Usage("请单独提交研究文件或 --goal 研究问题".into()));
            }
            let request = if args.positional.len()==1 && args.flag("goal").is_some(){
                research::derive::from_goal(&args)?
            }else{read_request(args.at(1, "推导请求")?)?};
            return jsonio::emit(&args, &research::derive::plan(&request,&tasks.root)?);
        }
        "research" => {
            if args.positional.len()>1 && args.flag("goal").is_some(){
                return Err(Fault::Usage("请单独提交研究文件或 --goal 研究问题".into()));
            }
            if args.flag("goal").is_some() && args.flag("model").is_none() && args.positional.len()==1{
                return research::derive::answer(&args,&tasks);
            }
            let request = match args.flag("model") {
                Some(model) if args.positional.len() == 1 => research::from_model(&args, model)?,
                Some(_) => return Err(Fault::Usage("请单独提供 --model 或研究请求文件".into())),
                None => read_request(args.at(1, "研究请求")?)?,
            };
            research::start(&tasks, request)?
        }
        "evolve" => evolution::start(&tasks, read_request(args.at(1, "协同编辑轮次")?)?)?,
        "live" => {
            let call = read_request(args.at(1, "会话请求")?)?;
            return jsonio::emit(&args, &local_host::call(&tasks.root, &call)?);
        }
        "narrate" => {
            let card: atlas_core::dynamics::NarrationReading =
                read_request(args.at(1, "叙述卡")?)?;
            if let Err(errors) = card.validate() {
                return Err(Fault::Usage(errors.join("；")));
            }
            let evidence = args.flag("evidence").map(|path| {
                std::fs::canonicalize(path)
                    .map(|value| value.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| path.to_string())
            });
            let submission = atlas_core::dynamics::NarrationSubmission {
                narration: card,
                evidence,
            };
            let response: Value =
                local_host::post(&tasks.root, "/api/narration", &submission)?;
            return jsonio::emit(&args, &response);
        }
        "queue" => {
            let id = id()?;
            let request = read_request(args.at(2, "步骤文件")?)?;
            tasks.queue(id, request)?
        }
        "retry" => {
            let id = id()?;
            let step = args.at(2, "步骤 id")?;
            let replacement = args
                .flag("with")
                .map(read_request::<StepRequest>)
                .transpose()?;
            tasks.retry(id, step, replacement)?
        }
        "pause" | "resume" => tasks.pause(id()?, command == "pause")?,
        "show" => tasks.show(id()?)?,
        "run" | "_run" => {
            let id = id()?;
            let selected = args.flag("step");
            let once = args.switch("next");
            let resume = args.switch("resume");
            let parallel = args
                .flag("parallel")
                .map(|value| {
                    value
                        .parse::<usize>()
                        .map_err(|_| Fault::Usage("--parallel 必须是正整数".into()))
                })
                .transpose()?
                .unwrap_or(1)
                .max(1);
            if command == "_run" {
                return run::execute(&tasks, id, selected, once, true, resume, parallel)
                    .map(|_| ());
            }
            if args.switch("background") {
                run::background(&tasks, id, selected, once, resume, parallel)?
            } else {
                run::execute(&tasks, id, selected, once, false, resume, parallel)?
            }
        }
        "watch" => return watch::watch(&tasks, &args, id()?),
        "list" => return list(&args, &tasks),
        "result" => return result(&args, &tasks, id()?),
        "serve" => return serve::stdio(&tasks, &workspace),
        "view" | "host" => {
            let port = args
                .flag("port")
                .unwrap_or("0")
                .parse::<u16>()
                .map_err(|_| Fault::Usage("--port 必须是 0 到 65535".into()))?;
            if args.switch("stop-if-idle") {
                let stopped: Value = local_host::post(&tasks.root, "/api/host/stop-if-idle", &serde_json::json!({}))?;
                return jsonio::emit(&args, &stopped);
            }
            if command == "host" || args.switch("headless") {
                return view::serve(&tasks, &workspace, port, args.switch("desktop-owned"));
            }
            return desktop::open(&tasks.root, port);
        }
        _ => {
            return Err(Fault::Usage(format!(
                "未知 agent 子命令 {command}，用 atlas agent --help 查看"
            )));
        }
    };
    show(&args, &task)
}

fn create_request(args: &Args, path: &str) -> Result<TaskRequest, Fault> {
    let Some(operation_id) = args.flag("operation") else {
        return read_request(path);
    };
    let id = args.required("id", "任务 id")?.to_owned();
    let goal = args.required("goal", "任务目标")?.to_owned();
    let budget = args.number("budget", "执行次数")?;
    let (catalog, _) = crate::catalog::discover()?;
    let operation = catalog.operation(operation_id).ok_or_else(|| {
        Fault::Usage(format!(
            "目录中没有操作 {operation_id}，用 atlas component catalog 查看"
        ))
    })?;
    let [port] = operation.inputs.as_slice() else {
        return Err(Fault::Usage(format!(
            "{operation_id} 有 {} 个输入端口，请用任务 JSON 明确绑定各端口",
            operation.inputs.len()
        )));
    };
    let value: Value = read_request(path)?;
    if value
        .get("schema")
        .and_then(Value::as_str)
        .is_some_and(|schema| schema != port.schema)
    {
        return Err(Fault::Usage(format!(
            "{operation_id}.{} 需要 schema 为 {} 的请求",
            port.name, port.schema
        )));
    }
    let inputs = BTreeMap::from([(
        port.name.clone(),
        InputValue::Inline {
            value: TypedValue {
                schema: port.schema.clone(),
                value,
            },
        },
    )]);
    Ok(TaskRequest {
        schema: REQUEST_SCHEMA.into(),
        id,
        goal,
        budget,
        workspace: None,
        store: None,
        solve: None,
        auto_promote: false,
        hooks: Vec::new(),
        steps: vec![StepRequest::new(
            operation_id,
            Action::Invoke {
                invocation: Invocation {
                    operation: operation_id.into(),
                    inputs,
                    id: None,
                },
                variant: None,
            },
        )],
    })
}

fn read_request<T: DeserializeOwned>(path: &str) -> Result<T, Fault> {
    if path == "-" {
        serde_json::from_reader(io::stdin().lock())
            .map_err(|error| Fault::Usage(format!("读请求 JSON：{error}")))
    } else {
        jsonio::read_json(path)
    }
}

fn show(args: &Args, task: &Task) -> Result<(), Fault> {
    if args.switch("json") {
        return jsonio::emit(args, &task.view());
    }
    println!(
        "{}  {}  次数 {}/{}",
        task.id,
        task.status(),
        task.used,
        task.budget
    );
    println!("{}", task.goal);
    let legacy = task.legacy_unverified_steps();
    for step in &task.steps {
        if let Some(attempt) = step.attempts.last() {
            println!(
                "  {}  {:?}  {}  #{}",
                step.id,
                attempt.status,
                attempt.request.action.label(),
                attempt.number
            );
            if legacy.contains(&step.id.as_str()) {
                println!("    legacy_unverified：该记录写入时还没有收尾状态词表，Ready 未经验证");
            }
            for issue in &attempt.issues {
                println!("    {}  {}", issue.message, issue.unlock);
            }
            if let Some(error) = &attempt.error {
                println!("    {error}");
            }
        }
        if let Some(request) = &step.next {
            println!("  {}  queued  {}", step.id, request.action.label());
        }
    }
    Ok(())
}

fn list(args: &Args, tasks: &Tasks) -> Result<(), Fault> {
    let tasks = tasks.list()?;
    if args.switch("json") {
        return jsonio::emit(args, &tasks.iter().map(Task::summary).collect::<Vec<_>>());
    }
    for task in tasks {
        println!(
            "{}  {}  {}/{}  {}",
            task.id,
            task.status(),
            task.used,
            task.budget,
            task.goal
        );
        let legacy = task.legacy_unverified_steps();
        if !legacy.is_empty() {
            println!(
                "  legacy_unverified: {}（该记录写入时还没有收尾状态词表，Ready 未经验证）",
                legacy.join(", ")
            );
        }
    }
    Ok(())
}

fn result(args: &Args, tasks: &Tasks, id: &str) -> Result<(), Fault> {
    let step = args.at(2, "步骤 id")?;
    let task = tasks.show(id)?;
    let number = args
        .flag("attempt")
        .map(str::parse::<u64>)
        .transpose()
        .map_err(|_| Fault::Usage("--attempt 必须是执行编号".into()))?;
    let attempt = task.attempt(step, number)?;
    if args.switch("value") {
        if args.switch("stderr") {
            return Err(Fault::Usage("--value 和 --stderr 指定了不同输出".into()));
        }
        return jsonio::emit(args, &attempt.value()?);
    }
    let path = if args.switch("stderr") {
        attempt
            .stderr
            .as_ref()
            .ok_or_else(|| Fault::Usage("这一步没有 worker 日志".into()))?
    } else {
        &attempt.artifact
    };
    let mut content = File::open(path)
        .map_err(|error| Fault::Runtime(format!("读 {}：{error}", path.display())))?;
    io::copy(&mut content, &mut io::stdout().lock()).map_err(runtime)?;
    Ok(())
}
