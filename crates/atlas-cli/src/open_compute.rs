//! Native open-computation provider protocol.

use std::io::{self, BufRead, Read, Write};

use atlas_open_compute::ComputeRequest;

use crate::{Args, Fault};

const USAGE: &str = "\
atlas open-compute —— 开放计算 provider 的原生数学内核
用法：
  atlas open-compute invoke <request.json> [--out <result.json>] [--json]
  atlas open-compute invoke - [--out <result.json>] [--json]
  atlas open-compute invoke --stream

请求/结果与 Python ComputeRequest / ComputeResult 同形。有效请求即使返回
needs_input / needs_backend / error 也以 0 退出；状态本身是答案。JSON 解析或
参数错误分别返回 1 或 2。--stream 每次读取一行 NDJSON 并立即输出一行结果。
";

pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    if command != "invoke" {
        return Err(Fault::Usage(format!(
            "未知 open-compute 子命令 `{command}`\n{USAGE}"
        )));
    }
    let args = Args::parse(&argv[1..], &["json", "stream"])?;
    if args.switch("stream") {
        if args.flag("out").is_some() {
            return Err(Fault::Usage("--stream 不支持 --out".into()));
        }
        return stream();
    }
    let path = args.at(0, "请求 JSON 文件，或 - 表示 stdin")?;
    let request: ComputeRequest = if path == "-" {
        let mut text = String::new();
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| Fault::Runtime(format!("读 stdin 失败：{error}")))?;
        serde_json::from_str(&text)
            .map_err(|error| Fault::Runtime(format!("解析请求失败：{error}")))?
    } else {
        crate::jsonio::read_json(path)?
    };
    let result = atlas_open_compute::invoke(request);
    if args.switch("json") || args.flag("out").is_some() {
        crate::jsonio::emit(&args, &result)
    } else {
        let text = serde_json::to_string_pretty(&result)
            .map_err(|error| Fault::Runtime(error.to_string()))?;
        println!("{text}");
        Ok(())
    }
}

fn stream() -> Result<(), Fault> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for (index, line) in stdin.lock().lines().enumerate() {
        let line =
            line.map_err(|error| Fault::Runtime(format!("读第 {} 行失败：{error}", index + 1)))?;
        if line.trim().is_empty() {
            continue;
        }
        let request: ComputeRequest = serde_json::from_str(&line).map_err(|error| {
            Fault::Runtime(format!(
                "第 {} 行不是有效 ComputeRequest：{error}",
                index + 1
            ))
        })?;
        let result = atlas_open_compute::invoke(request);
        let text =
            serde_json::to_string(&result).map_err(|error| Fault::Runtime(error.to_string()))?;
        writeln!(stdout, "{text}")
            .map_err(|error| Fault::Runtime(format!("写结果失败：{error}")))?;
        stdout
            .flush()
            .map_err(|error| Fault::Runtime(format!("刷新结果失败：{error}")))?;
    }
    Ok(())
}
