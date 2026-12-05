//! Agent 环境清单：CLI 与 MCP 共用同一份运行时事实和使用入口。

use std::path::Path;

use serde_json::{json, Value};

use super::task::{StepRequest, TaskRequest, Tasks, REQUEST_SCHEMA};
use super::{local_host, serve::tools};
use crate::worker::{resolve_python, resolve_worker};
use crate::{jsonio, Args, Fault};

/// The PEP 621 entry-point group that third-party packages publish worker operations under.
///
/// It is the worker protocol interface plus '_ops', derived exactly the way the Python
/// worker derives it ('python/worker_protocol.py::_worker_ops_group'), so the CLI text and
/// the runtime discovery read one name instead of keeping two copies of it.
fn worker_ops_entry_point_group() -> String {
    format!("{}_ops", atlas_core::worker_protocol_interface())
}

pub(super) fn run(args: &Args, tasks: &Tasks, workspace: &Path) -> Result<(), Fault> {
    let manifest = manifest(&tasks.root, workspace);
    if args.switch("json") || args.flag("out").is_some() {
        return jsonio::emit(&args, &manifest);
    }
    println!("Atlas Agent 环境 {}", env!("CARGO_PKG_VERSION"));
    println!("工作区：{}", workspace.display());
    println!("任务根：{}", tasks.root.display());
    println!(
        "本机 Agent 接口：{}",
        manifest["interfaces"]["workspace"]["url"]
            .as_str()
            .unwrap_or("运行 atlas workspace 启动")
    );
    println!("研究 Agent：atlas agent research <研究.json>");
    println!("模型动态窗口：atlas workspace");
    println!(
        "Worker：{}（{}）",
        manifest["worker_entry"].as_str().unwrap_or("未找到"),
        manifest["runtime"]["worker"]["source"]
            .as_str()
            .unwrap_or("missing")
    );
    println!(
        "Python：{}（{}）",
        manifest["python_command"].as_str().unwrap_or("未找到"),
        manifest["runtime"]["python"]["source"]
            .as_str()
            .unwrap_or("missing")
    );
    println!("MCP：atlas agent serve --root <目录>");
    println!("快速引导：atlas agent guide [--json]");
    println!("参数程序：atlas agent validate <任务.json> --json；详细机器说明使用 --json");
    Ok(())
}

pub(super) fn guide(args: &Args, tasks: &Tasks, workspace: &Path) -> Result<(), Fault> {
    let doc = workflow_guide(&tasks.root, workspace);
    if args.switch("json") || args.flag("out").is_some() {
        return jsonio::emit(args, &doc);
    }
    println!("Atlas Agent 速查指南（{}）", env!("CARGO_PKG_VERSION"));
    println!("任务根：{} | 工作区：{}", tasks.root.display(), workspace.display());
    println!("\n核心科研路线：");
    if let Some(routes) = doc["routes"].as_array() {
        for route in routes {
            let route_id = route["id"]
                .as_u64()
                .map_or_else(|| "?".to_string(), |id| id.to_string());
            println!(
                "  {}. {} — {}",
                route_id,
                route["title"].as_str().unwrap_or(""),
                route["when"].as_str().unwrap_or("")
            );
            println!("     CLI: {}", route["cli"].as_str().unwrap_or(""));
            if let Some(mcp) = route["mcp"].as_str() {
                println!("     MCP: {}", mcp);
            }
        }
    }
    println!("\n关键不变量（不可折叠）：");
    if let Some(rules) = doc["soundness_rules"].as_array() {
        for rule in rules {
            println!("  - {}", rule.as_str().unwrap_or(""));
        }
    }
    Ok(())
}

/// Agent 面的路线表（总入口帮助与 `atlas agent guide` 共用的单一来源）。
pub(crate) fn route_table() -> Value {
    json!({
        "routes": [
            {
                "id": 1,
                "name": "discover",
                "title": "发现环境、能力目录与缺口",
                "when": "首次接入或不确定有哪些组件、公式、Worker 操作可用时",
                "cli": "atlas agent environment --json && atlas agent coverage --json",
                "mcp": "atlas_environment({}) / atlas_catalog({\"coverage\": true}) / atlas_catalog({\"component\": \"worker\"})"
            },
            {
                "id": 2,
                "name": "research",
                "title": "按目标或陌生模型自主规划研究",
                "when": "只给定研究目标、或只有一个模型路径需要自动找输入与分歧实验时",
                "cli": "atlas agent research --goal \"...\" 或 atlas agent research --model <path> --trials 24",
                "mcp": "atlas_task({\"action\": \"research\", \"id\": \"...\", \"goal\": \"...\", \"budget\": 8, \"solve\": ...})"
            },
            {
                "id": 3,
                "name": "pipeline",
                "title": "声明式多步流水线（先校验、后执行、可重放）",
                "when": "串联 Rust 组件(invoke)、Python Worker(worker)、在线编辑(live) 与 CLI(native) 时",
                "cli": "atlas agent validate task.json --json && atlas agent create task.json && atlas agent run <id>（或用 atlas agent compile --goal \"...\" --out task.json 一键生成）",
                "mcp": "atlas_task({\"action\": \"validate|create|run|result\", ...}) + atlas_check({\"artifact\": ...})"
            },
            {
                "id": 4,
                "name": "live_and_evolve",
                "title": "常驻会话逐 token 观测与协同权重编辑",
                "when": "需要在不中断前缀的情况下改写具名权重、审计保护样本或开启桌面观测窗时",
                "cli": "atlas workspace / atlas agent live <req.json> / atlas agent evolve <cycle.json>",
                "mcp": "atlas_live({\"action\": \"open|step|edit|cooperate|adopt|restore|close\", ...})"
            },
            {
                "id": 5,
                "name": "specimens_and_papers",
                "title": "虚构模型（模型替身）与论文三联考场 / 跨任务组合",
                "when": "做 P0 精确有理代数/桥接/幂等证明、P1 连续 DAG 仿射认证，或运行论文主张与跨论文组合流水线时",
                "cli": "atlas component invoke <req.json> / atlas rsi loop --auto-lab --lab-op paper",
                "mcp": "atlas_invoke({\"invocation\": {\"operation\": \"worker.paper_gauntlet|worker.specimen_bridge|worker.continuous_equivalence\", ...}})"
            },
            {
                "id": 6,
                "name": "verify",
                "title": "复核结论与怀疑者剧本",
                "when": "拿到一份回执或报告，要核对可复算性、参照与反例时",
                "cli": "atlas check <产物.json> --json（--bundle 校验跨产物身份）；atlas capability explain <schema> --json 查生产者与消费方",
                "mcp": "atlas_check({\"artifact\": \"...\"})"
            },
            {
                "id": 7,
                "name": "extend",
                "title": "扩展能力面（Worker 操作、公式方法包、后端）",
                "when": "需要新增 Python Worker 操作、纯公式方法或注册外部执行后端时",
                "cli": format!("python/worker_op_<name>.py 或包入口 [project.entry-points.\"{}\"]；ATLAS_MATH_METHODS / ATLAS_COMPOSITIONS；atlas backend register；登记 command_routes.json 的命令组自动暴露为 native.<group> 目录操作（component invoke / atlas_invoke / 任务 invoke 步骤直调）", worker_ops_entry_point_group()),
            }
        ],
        "soundness_rules": [
            "三值逻辑不折叠：missing / needs_backend / undetermined 绝不折算成 0 或 false",
            "证据层级隔离（P0–P4）：P3 浮点数值与 P4 统计抽样只能提议/验证，不能冒充 P0/P1/P2 定理证书",
            "安慰剂分层（V1–V3）：V1 结构零与 V2 权重零要求严格近零，V3 须显式正容差区分效度与效用"
        ]
    })
}

pub(super) fn workflow_guide(task_root: &Path, workspace: &Path) -> Value {
    let mut doc = json!({
        "atlas_version": env!("CARGO_PKG_VERSION"),
        "workspace": workspace.to_string_lossy(),
        "task_root": task_root.to_string_lossy(),
    });
    let table = route_table();
    doc["routes"] = table["routes"].clone();
    doc["soundness_rules"] = table["soundness_rules"].clone();
    doc
}

pub(super) fn manifest(task_root: &Path, workspace: &Path) -> Value {
    let (worker, worker_error) = match resolve_worker(None) {
        Ok(resolved) => (Some(resolved), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let python = resolve_python(None);
    let atlas_binary = std::env::current_exe()
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "atlas".into());
    let runtime_root = worker.as_ref().and_then(|resolved| {
        resolved
            .path
            .parent()
            .and_then(Path::parent)
            .map(|path| path.to_string_lossy().into_owned())
    });
    let tasks = Tasks {
        root: task_root.to_path_buf(),
    };
    let store = tasks.default_store(workspace);
    let tool_names: Vec<_> = tools::definitions()
        .into_iter()
        .map(|tool| tool["name"].clone())
        .collect();
    json!({
        "atlas_version": env!("CARGO_PKG_VERSION"),
        "workspace": workspace.to_string_lossy(),
        "task_root": task_root.to_string_lossy(),
        "store": store.to_string_lossy(),
        "worker_entry": worker.as_ref().map(|resolved| resolved.path.to_string_lossy()),
        "python_command": python.command,
        "worker_protocol": atlas_core::worker_protocol_contract(),
        "runtime": {
            "atlas_binary": atlas_binary,
            "worker": {
                "available": worker.is_some(),
                "source": worker.as_ref().map(|resolved| resolved.source.as_str()).unwrap_or("missing"),
                "error": worker_error,
            },
            "python": {
                "source": python.source.as_str(),
                "packaged": python.source.as_str() == "packaged",
            },
            "runtime_root": runtime_root,
            "callback": "worker 进程内的 ATLAS_BIN 由当前 Atlas 设置",
        },
        "interfaces": {
            "workspace": {
                "command": "atlas workspace --root <目录>",
                "desktop_entry": if cfg!(windows) { Some("atlas-desktop.exe") } else { None },
                "desktop_supported": cfg!(windows),
                "transport": if cfg!(windows) { "native_window" } else { "local_api" },
                "headless_command": "atlas workspace --headless --root <目录>",
                "observation_endpoint": "/api/dynamics",
                "url": local_host::address(task_root),
            },
            "cli": {
                "guide": "atlas agent guide [--json]",
                "compile": "atlas agent compile --goal <研究目标> [--evidence P0..P4] [--out <任务.json>] [--json]",
                "research": "atlas agent research <研究.json>",
                "evolve": "atlas agent evolve <进化请求.json>",
                "live": "atlas agent live <会话请求.json>",
                "environment": "atlas agent environment --json",
                "validate": "atlas agent validate <任务.json> --json",
                "create": "atlas agent create <任务.json>",
                "run": "atlas agent run <任务id> [--background]",
                "show": "atlas agent show <任务id>",
            },
            "mcp": {
                "command": "atlas agent serve --root <目录>",
                "transport": "stdio-ndjson",
                "protocol_versions": ["2025-11-25", "2025-06-18"],
                "tools": tool_names,
            },
        },
        "parameter_programming": {
            "request_contract": REQUEST_SCHEMA,
            "request_schema": schemars::schema_for!(TaskRequest),
            "step_schema": schemars::schema_for!(StepRequest),
            "step_kinds": ["invoke", "worker", "live", "native"],
            "request_features": ["steps", "solve"],
            "research_schema": schemars::schema_for!(super::research::ResearchRequest),
            "research_inputs": {"steps":"caller-defined program", "solve":"typed catalog route search, optionally followed by steps"},
            "worker_dataflow": {"inputs":"bindings", "declared_output":"output_schema","receipt":"done.output"},
            "native_steps": "显式提交已登记的一次性 Atlas 命令组与参数数组，标准输出和退出状态保存在本次尝试。",
            "binding_kinds": ["inline", "artifact", "named", "step", "extract", "missing"],
            "actions": ["research", "evolve", "validate", "create", "queue", "run", "pause", "resume", "retry", "show", "list", "result"],
            "recommended_order": ["atlas_environment", "atlas_catalog", "atlas_schema", "atlas_task.validate", "atlas_task.create", "atlas_task.run"],
            "budget_unit": "step_attempt",
            "resume_granularity": "step",
            "task_handoff": "同一任务根目录",
            "cross_task_bindings": "显式 InputValue 与调用方可访问的同一 store",
            "model_operations": {
                "cli": "atlas component catalog --component model",
                "mcp_catalog_arguments": {"component": "model"}
            },
            "cooperative_edits": {
                "study_schema": atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_STUDY,
                "report_schema": atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_REPORT,
                "patch_schema": atlas_core::cooperative_patch::SCHEMA_COOPERATIVE_PATCH,
                "restore_action": "restore",
                "cycle_cli": "atlas agent evolve <request.json>",
                "cycle_mcp": {"tool":"atlas_task","action":"evolve"},
                "trial_action": "cooperate",
                "trial_effect": "measure and restore all candidate weights at the requested token boundary",
                "adoption_action": "adopt",
                "receipt_pointer": "/cooperation/proposal",
                "conditional_task_field": "if_eligible",
                "directions": "recursion.edit_direction",
                "decision": "recursion.edit_decision"
            },
        },
        "workflow_guide": workflow_guide(task_root, workspace),
        "boundaries": {
            "agent": "native_typed_goal_planner_task_orchestrator_and_replay_verifier",
            "decision_model": "caller_authorized_selection_over_typed_measurements_and_receipts",
            "research_model_and_backend": "caller_selected_model_and_open_backend_registry",
            "controlled_specimens": "first_class_executable_models_symbolic_operators_bridges_and_certified_oracles",
            "user_interface": "native_win32_desktop_local_http_api_and_mcp_stdio",
            "live_session_owner": "task_root_workspace_process",
            "python_third_party_dependencies": "open_runtime_venv_or_packaged_python_home_with_extensible_worker_ops",
            "side_effect_operations": "explicit_write_annotations_in_catalog_preserving_immutable_parent_versions_and_receipts",
        },
    })
}
