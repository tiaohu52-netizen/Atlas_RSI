//! atlas —— atlas 引擎的二进制入口（PROTOCOL §4）。
//!
//! 总入口即 Agent 面：顶层帮助由 [`agent::environment::route_table`] 单源生成，
//! 与 `atlas agent guide` 是同一份数据；组命令与操作清单以
//! `atlas agent coverage --json` 为准，不在这里手抄。
//!
//! 退出码：**0** 成功 / **1** 运行失败 / **2** 用法错。
//!
//! **为什么手写参数解析**：所有子命令共用同一参数面，协议要求「用法错必须精确到退出码 2」——
//! 每个分支的退出码都是显式的，不会出现「框架把用法错当运行失败」。
//!
//! **为什么 schema 走 atlas-core 而不是本地生成**：PROTOCOL §3 第一层闸的契约层
//! 是「由类型生成的 JSON Schema」；schema 的唯一源头是 atlas-core 的 `try_schema_of`，
//! CLI 只负责把它落到文件里。手写一份同样的 schema 就是制造漂移。

#![forbid(unsafe_code)]

mod agent;
mod args;
mod backend;
mod capability;
mod catalog;
mod commands;
mod component;
mod compute;
mod formula;
mod foundry;
mod explore;
mod flow;
mod job;
mod jsonio;
mod ledger;
mod machine;
mod measurement;
mod model;
mod observe;
mod present;
mod prescribe;
mod query;
mod recursion;
mod response;
mod role;
mod rsi;
mod selfmeasure;
mod session;
mod space;
mod tokens;
mod worker;

pub(crate) use args::{Args, Fault};

/// 成功。
const EXIT_OK: i32 = 0;
/// 运行失败（产物不合格、store 读不到、worker 报错……）。
const EXIT_FAIL: i32 = 1;
/// 用法错（参数不对、请求不合法）。
const EXIT_USAGE: i32 = 2;

/// 总入口帮助：与 `atlas agent guide` 同源的路线表生成，不手写命令清单。
fn usage_text() -> String {
    let table = agent::environment::route_table();
    let mut text = String::from(
        "Atlas  模型测量、实验和复算\n\n\
         atlas --version                               版本与发行身份\n\
         入口是 Agent 面（系统自描述；完整清单：atlas agent coverage --json）：\n\
         \x20 atlas agent guide [--json]                 核心路线、可靠性规则与 CLI/MCP 模板\n\
         \x20 atlas agent coverage --json                操作、公式、Worker、CLI、schema 实时清单\n\
         \x20 atlas capability explain <op> [--json]     某个操作的输入输出与邻居\n\
         \x20 atlas capability route --from <A> --to <B> [--json]  跨类型的计算路径\n\
         \x20 atlas component invoke <请求.json>          调用目录中的操作\n\
         \x20 atlas agent environment --json             任务根、解释器、Worker 与后端\n\n\
         核心路线（--json 另含 MCP 模板）：\n",
    );
    if let Some(routes) = table["routes"].as_array() {
        for route in routes {
            let id = route["id"]
                .as_u64()
                .map_or_else(|| "?".to_string(), |value| value.to_string());
            text.push_str(&format!(
                "  {}. {} — {}\n       {}\n",
                id,
                route["title"].as_str().unwrap_or(""),
                route["when"].as_str().unwrap_or(""),
                route["cli"].as_str().unwrap_or(""),
            ));
        }
    }
    text.push_str("\n可靠性规则（不可折叠）：\n");
    if let Some(rules) = table["soundness_rules"].as_array() {
        for rule in rules {
            text.push_str(&format!("  - {}\n", rule.as_str().unwrap_or("")));
        }
    }
    text.push_str(
        "\n各命令组的参数：atlas <命令> --help；任务流水线可用 kind:\"native\" 直调其中可显式提交的组。\n\
         全部命令组与操作清单：atlas agent coverage --json。\n\
         第一次运行见 README.md。退出码：0 成功 / 1 运行失败 / 2 用法错误。\n",
    );
    text
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&argv) {
        Ok(()) => EXIT_OK,
        Err(Fault::Usage(msg)) => {
            eprintln!("[用法错] {msg}");
            eprint!("{}", usage_text());
            EXIT_USAGE
        }
        Err(Fault::Runtime(msg)) => {
            eprintln!("[运行失败] {msg}");
            EXIT_FAIL
        }
        Err(Fault::Exit(code)) => code,
    };
    std::process::exit(code);
}

/// 派发子命令。
fn run(argv: &[String]) -> Result<(), Fault> {
    let cmd = match argv.first() {
        Some(c) => c.as_str(),
        None => return Err(Fault::Usage("没有子命令".to_string())),
    };
    let rest: &[String] = &argv[1..];
    // 命令组共用顶层帮助。`compute compare` 另有参数说明。
    if matches!(cmd, "schema" | "protocol" | "discipline" | "ir" | "tool" | "consume" | "check" | "store")
        && args::print_help(&usage_text(), rest)
    {
        return Ok(());
    }
    if cmd == "compute"
        && rest.first().map(String::as_str) != Some("compare")
        && args::print_help(&usage_text(), rest)
    {
        return Ok(());
    }
    match cmd {
        "agent" => agent::cmd_agent(rest),
        "workspace" => {
            let mut options = vec!["view".to_owned()];
            options.extend_from_slice(rest);
            agent::cmd_agent(&options)
        }
        "rsi" => rsi::run(rest),
        "machine" => machine::run(rest),
        "schema" => commands::cmd_schema(rest),
        "protocol" => commands::cmd_protocol(rest),
        "discipline" => commands::cmd_discipline(rest),
        "ir" => commands::cmd_ir(rest),
        "tool" => commands::cmd_tool(rest),
        "consume" => commands::cmd_consume(rest),
        "check" => commands::cmd_check(rest),
        "component" => component::run(rest),
        "capability" => capability::run(rest),
        "session" => session::run(rest),
        "measurement" => measurement::run(rest),
        "space" => space::run(rest),
        "backend" => backend::run(rest),
        "compute" => compute::run(rest),
        "formula" => formula::run(rest),
        "observe" => observe::run(rest),
        "query" => query::run(rest),
        "response" => response::run(rest),
        "explore" => explore::run(rest),
        "flow" => flow::run(rest),
        "store" => commands::cmd_store(rest),
        "plan" => job::cmd_plan(rest),
        "prescribe" => prescribe::run(rest),
        "selfmeasure" => selfmeasure::run(rest),
        "ledger" => ledger::run(rest),
        "report" => job::cmd_report(rest),
        "tokens" => tokens::run(rest),
        "role" => role::run(rest),
        "model" => model::run(rest),
        "foundry" => foundry::run(rest),
        "recursion" => recursion::run(rest),
        "worker" => worker::cmd_worker(rest),
        "-h" | "--help" | "help" => {
            print!("{}", usage_text());
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("atlas {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(Fault::Usage(format!(
            "未知子命令 {other:?}；atlas agent guide 是路线入口，atlas agent coverage --json 是完整清单"
        ))),
    }
}
