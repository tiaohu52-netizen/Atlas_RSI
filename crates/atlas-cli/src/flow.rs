//! 读取 `atlas.plan/1` 计划并用 `atlas-flow` 库检查依赖和引用。

use std::fs;

use atlas_flow::{validate_json_with_path, ReceiptStatus};

use crate::{Args, Fault};

/// 用法。
const USAGE: &str = "用法: atlas flow validate --plan <计划.json> [--json]";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "validate" => validate(&argv[1..]),
        other => Err(Fault::Usage(format!("未知 flow 子命令 `{other}`\n{USAGE}"))),
    }
}

fn validate(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args
        .flag("plan")
        .ok_or_else(|| Fault::Usage("必须提供 --plan <计划.json>".to_string()))?;
    let bytes =
        fs::read(path).map_err(|err| Fault::Runtime(format!("读取计划 {path} 失败：{err}")))?;
    let receipt = validate_json_with_path(&bytes, Some(path));
    let text = serde_json::to_string_pretty(&receipt)
        .map_err(|err| Fault::Runtime(format!("序列化 receipt 失败：{err}")))?;
    println!("{text}");
    match receipt.status {
        ReceiptStatus::Valid => Ok(()),
        // 计划被拒不是用法错（参数本身是对的），但旧 bin 用 2 区分「被拒」；
        // 主入口沿用退出码 2，保持调用方脚本可迁移。
        ReceiptStatus::Rejected => Err(Fault::Runtime("计划被拒绝（详见 receipt）".to_string())),
    }
}
