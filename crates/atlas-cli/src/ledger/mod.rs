//! `atlas ledger`：决策账本的唯一入口。
//!
//! 子命令各自对应一个契约，互不混用：
//!
//! ```text
//! atlas ledger role   --input <role.json> [--cond-threshold N] --out <role.json>
//! atlas ledger report --role <role.json> [--extra <self_report.json>] [--cross-model] --out <self_report.json>
//! atlas ledger query  --reports <self_report.json> --queries <query.json> --budget N --out <plan.json>
//! atlas ledger program --input <program.json> [--reach-floor N] --out <ledger.json>
//! atlas ledger audit  [--report ...] [--role ...] [--query ...] [--program ...] [--out ...]
//! ```
//!
//! 生产/消费链：`role → report → query → audit`，`program → audit`；
//! 每个产物都有下游消费者，不存在“只生成没人读”的契约。

use std::path::PathBuf;

use crate::jsonio::read_json;
use crate::{Args, Fault};

mod audit;
mod program;
mod query;
mod report;
mod role;

/// 命令组用法；每个子命令一行，帮助先于参数解析。
const USAGE: &str = "\
用法：
  atlas ledger role    --input <file> [--cond-threshold N] --out <file>
          计算三索引角色卡 atlas.role/1（R(z,f,v) 与三元组同时落盘）
  atlas ledger report  --role <file> [--extra <file>] --out <file>
          生成自告知账本 atlas.self_report/1（可靠性代数重算 allowed_use）
  atlas ledger query   --reports <file> --queries <file> --budget N --out <file>
          VoI/cost 查询规划 atlas.query_plan/1
  atlas ledger program --input <file> [--reach-floor N] --out <file>
          函数账本 + 程序账本 atlas.program_ledger/1
  atlas ledger audit   [--report F] [--role F] [--query F] [--program F] [--out F]
          逐条检查 §20.8 不变量；有违规时退出码 1
  契约导出统一走 atlas schema（--list/--all/--kind）。
";

pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let sub = argv
        .first()
        .map(|value| value.as_str())
        .ok_or_else(|| Fault::Usage("ledger 缺子命令".to_string()))?;
    let rest = &argv[1..];
    match sub {
        "role" => role::cmd_role(rest),
        "report" => report::cmd_report(rest),
        "query" => query::cmd_query(rest),
        "program" => program::cmd_program(rest),
        "audit" => audit::cmd_audit(rest),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Fault::Usage(format!("ledger 未知子命令 {other:?}"))),
    }
}

fn out_path(args: &Args) -> Result<PathBuf, Fault> {
    args.flag("out")
        .map(PathBuf::from)
        .ok_or_else(|| Fault::Usage("缺 --out".to_string()))
}

fn read_required(args: &Args, flag: &str, what: &str) -> Result<String, Fault> {
    args.flag(flag)
        .map(|value| value.to_string())
        .ok_or_else(|| Fault::Usage(format!("缺 --{flag}（{what}）")))
}
