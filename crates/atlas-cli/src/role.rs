//! 从标准输入读取配对效应，返回优先级和 Benjamini–Hochberg 校正后的 q 值。

use std::io::{self, Read, Write};

use atlas_role::{compute, ImpactInput};

use crate::Fault;

const USAGE: &str = "用法: atlas role compute < 输入.json > 输出.json";

/// `atlas role` 的入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "compute" => compute_stdin(),
        other => Err(Fault::Usage(format!("未知 role 子命令 `{other}`\n{USAGE}"))),
    }
}

fn compute_stdin() -> Result<(), Fault> {
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| Fault::Runtime(format!("读取 stdin 失败：{e}")))?;
    let input: ImpactInput = serde_json::from_str(&buf)
        .map_err(|e| Fault::Runtime(format!("输入 JSON 解析失败：{e}")))?;
    let out = compute(&input).map_err(|e| Fault::Runtime(format!("聚合失败：{e}")))?;
    let text =
        serde_json::to_string(&out).map_err(|e| Fault::Runtime(format!("输出序列化失败：{e}")))?;
    writeln!(io::stdout(), "{text}").map_err(|e| Fault::Runtime(format!("写 stdout 失败：{e}")))?;
    Ok(())
}
