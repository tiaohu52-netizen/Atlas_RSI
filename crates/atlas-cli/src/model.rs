//! `atlas model`：模型运行时命令的统一命名空间。
//!
//! **这里不再有 `python -m atlas_runtime.cli`**（实测破口，研究分析报告 §8.3.1）：
//! PY-8 退役了 Python 侧的 `atlas_runtime/cli.py`（argparse + `__main__` ⇒ 第二个命令入口），
//! 但转发层没跟上，而那个文件已经不存在 ⇒ 除了 `--help`，子命令全都起不来，
//! 报的还是「起不来 atlas_runtime」这种把 wiring 问题说成环境问题的消息。
//!
//! 现在的形状：命令仍是 Python 侧的**函数形态**（`atlas_runtime/commands/<名字>.py`
//! 的 `main(<XxxArgs>)`，或 `atlas_runtime/api.py` 的 typed 关键字函数），
//! 但由**唯一的 Python 进程入口** `python/atlas_worker.py` 按 PROTOCOL §1.1 的请求执行
//! （`op=command`）。CLI 侧只负责装配请求、透传响应行、把退出码原样交回。
//!
//! 命令名单不写在 Rust 里：`atlas model --list` 让 worker 扫它自己的命名空间。
//! 这样新增一条命令是新增一个 Python 模块，不需要改这个文件 —— 也不给 Rust 造出
//! 第二份「哪些命令存在」的表（那份表迟早和代码分叉）。

use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use crate::worker::{locate_worker, pump_worker, python_command};
use crate::{Args, Fault};

const USAGE: &str = "\
用法:
  atlas model --list
        列出 worker 的 op=command 能接的函数形态命令（由 worker 扫描自己的命名空间得出）
  atlas model <命令> [--json '<入参 json>' | --json-file <路径>] [--python <解释器>] [--worker <脚本>]
        把一条命令转给唯一的 Python 入口（python/atlas_worker.py，PROTOCOL §1.1 op=command）
        入参是那类命令的 typed 字段：缺哪个、多哪个都点名，不从代码里补默认值
  atlas model --help
        打印本说明

退出码：0 成功 / 1 运行失败 / 2 用法错（PROTOCOL）；命令自己给的结果码原样透出，本命名空间不改写它。
模型测量不走这里：那是 worker op（ping / declare / probe / observe / measure / intervene / capture / unload）
与 `atlas compute run` 的事。
";

pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    // 任意位置出现帮助写法都只打印本命名空间的用法，不转发给 worker。
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &["list"])?;
    let request = if args.switch("list") {
        json!({"op": "command", "list": true})
    } else {
        let command = args.at(0, "命令名（或 --list / --help）")?;
        json!({"op": "command", "command": command, "args": input_of(&args)?})
    };
    dispatch(&request, &args)
}

/// `--json '<对象>'` / `--json-file <路径>`；两者都不给就是空入参（必填字段由 worker 点名）。
fn input_of(args: &Args) -> Result<Value, Fault> {
    let raw = match (args.flag("json"), args.flag("json-file")) {
        (Some(text), None) => text.to_string(),
        (None, Some(path)) => std::fs::read_to_string(PathBuf::from(path))
            .map_err(|error| Fault::Runtime(format!("读取 --json-file {path}：{error}")))?,
        (Some(_), Some(_)) => {
            return Err(Fault::Usage(
                "--json 与 --json-file 只能给一个：两份入参没有哪份生效这一说".to_string(),
            ));
        }
        (None, None) => return Ok(json!({})),
    };
    let value: Value = serde_json::from_str(raw.trim())
        .map_err(|error| Fault::Usage(format!("命令入参不是合法 JSON：{error}")))?;
    if !value.is_object() {
        return Err(Fault::Usage(
            "命令入参必须是一个 JSON 对象（字段名 → 值）".to_string(),
        ));
    }
    Ok(value)
}

/// 装配 worker 进程、送请求、透传响应，并把命令的退出码语义原样交回。
fn dispatch(request: &Value, args: &Args) -> Result<(), Fault> {
    let script = locate_worker(args.flag("worker"))?;
    let python = python_command(args.flag("python"));
    let text = serde_json::to_string(request)
        .map_err(|error| Fault::Runtime(format!("序列化请求：{error}")))?;
    let mut cmd = Command::new(&python);
    cmd.arg(&script);
    // 行集 / 设备这类运行环境旗标与 `atlas worker` 共用同一份转法（worker::attach_runtime_flags）。
    crate::worker::attach_runtime_flags(&mut cmd, args);
    crate::worker::configure_worker_environment(&mut cmd)?;
    let child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // 命令自己的打印与 worker 日志都走 stderr（PROTOCOL §1：stdout 只有响应行）。
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| {
            Fault::Runtime(format!(
                "起不来 worker（{python} {}）：{error}",
                script.display()
            ))
        })?;
    let pumped = pump_worker(child, &text)?;
    if let Some(problem) = pumped.broken {
        return Err(Fault::Runtime(format!(
            "worker 输出有一行不符合协议 §1.2：{problem}"
        )));
    }
    // 命令的退出码是这条请求的结果（done 行里那份），优先于进程码。
    if let Some(code) = pumped.command_exit {
        return Err(Fault::Exit(code as i32));
    }
    if pumped.error {
        return Err(Fault::Exit(if pumped.exit == 0 {
            1
        } else {
            pumped.exit as i32
        }));
    }
    if !pumped.done {
        return Err(Fault::Runtime(format!(
            "worker 没有回 done 行（进程退出码 {}）",
            pumped.exit
        )));
    }
    if pumped.exit != 0 {
        return Err(Fault::Exit(pumped.exit as i32));
    }
    Ok(())
}
