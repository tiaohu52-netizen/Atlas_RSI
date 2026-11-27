//! `atlas space`：模型空间的诊断入口。
//!
//! 这里只做一件事：把 `atlas.model_space/1` 读进来，报告 grounded 引用
//! 是否成立、哪些实体缺真实载荷、哪些 dtype / 操作符需要后端。
//! **不做降级**：引用悬空是违规；缺载荷就是 `missing`；不认识就是
//! `needs_backend`。三者都不会被折叠成「通过」。

use std::fs;

use atlas_space::diagnose::diagnose;
use atlas_space::geometry::{RegionUnit, SCHEMA_REGION_UNIT};
use atlas_space::ModelSpace;

use crate::{Args, Fault};

/// 用法。
const USAGE: &str = "\
用法:
  atlas space check <模型空间.json> [--json]
  atlas space region --id <id> --module <模块/张量键> --dim <lo:hi>
                     [--frame <帧>] [--role <角色>] [--out <文件>]";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "check" => check(&argv[1..]),
        "region" => region(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 space 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "模型空间文件")?;
    let bytes =
        fs::read(path).map_err(|err| Fault::Runtime(format!("读取模型空间 {path} 失败：{err}")))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| Fault::Runtime(format!("模型空间不是合法 JSON：{err}")))?;
    let space = ModelSpace::from_json_value(&value)
        .map_err(|err| Fault::Runtime(format!("模型空间契约不成立：{err}")))?;
    let report = diagnose(&space);
    if args.switch("json") {
        let text =
            serde_json::to_string_pretty(&report).map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
    } else {
        println!("{}", report.summary());
    }
    if !report.ok {
        return Err(Fault::Runtime(format!(
            "模型空间有 {} 条引用违规（见上）",
            report.violations.len()
        )));
    }
    Ok(())
}

fn region(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let id = args.required("id", "region id")?;
    let module = args.required("module", "模块/张量键")?;
    let dim = args.required("dim", "切片 lo:hi")?;
    let (lo, hi) = dim
        .split_once(':')
        .ok_or_else(|| Fault::Usage("--dim 必须形如 lo:hi".into()))?;
    let lo: usize = lo
        .parse()
        .map_err(|_| Fault::Usage("--dim 的 lo 必须是非负整数".into()))?;
    let hi: usize = hi
        .parse()
        .map_err(|_| Fault::Usage("--dim 的 hi 必须是非负整数".into()))?;
    let region = RegionUnit {
        schema: SCHEMA_REGION_UNIT.into(),
        id: id.to_string(),
        module: module.to_string(),
        dim: [lo, hi],
        frame: args.flag("frame").map(str::to_string),
        role: args.flag("role").map(str::to_string),
        meta: Default::default(),
    };
    let errors = region.validate();
    if !errors.is_empty() {
        return Err(Fault::Usage(format!("region 不合约：{}", errors.join("；"))));
    }
    let bytes = serde_json::to_vec_pretty(&region)
        .map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(path) => std::fs::write(path, bytes)
            .map_err(|error| Fault::Runtime(format!("写入 {path}：{error}"))),
        None => {
            println!(
                "{}",
                String::from_utf8(bytes).map_err(|error| Fault::Runtime(error.to_string()))?
            );
            Ok(())
        }
    }
}
