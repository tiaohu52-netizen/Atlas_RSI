//! `atlas query`：部分绑定 → 解集（`atlas.query/1` → `atlas.query_result/1`）。
//!
//! 输入是一整包查询：computation 实际引用谁，谁才需要绑定。`check` 只校验
//! 查询自洽性；`run` 校验后求解，再用同一查询核对结果，最后原样输出
//! `atlas.query_result/1`。
//!
//! 退出码：
//! - `check`：合格 0，不合格 1，用法错 2；
//! - `run`：`ok` / `partial` / `empty` / `needs_backend` / `unknown` 都是 0
//!   （结果本身就是答案）；`error` 是 1；用法错 2。

use atlas_compute::{solve, Query, QueryStatus, SCHEMA_QUERY};
use serde_json::json;

use crate::{Args, Fault};

/// 子命令用法。
const USAGE: &str = "\
atlas query —— 部分绑定 → 解集（atlas.query/1）
用法：
  atlas query check <查询.json> [--json]
        校验查询：computation 合格、绑定 ground、target 单位一致、预算 ≥ 1
  atlas query run <查询.json> [--out <结果.json>]
        校验后求解，产出 atlas.query_result/1；结果与查询不一致时拒绝输出

退出码：0 成功 / 1 运行失败（含 error 结果）/ 2 用法错
";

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
        "run" => run_one(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 query 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn read_query(path: &str) -> Result<Query, Fault> {
    let value: serde_json::Value = crate::jsonio::read_json(path)?;
    let schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or_default();
    if schema != SCHEMA_QUERY {
        return Err(Fault::Usage(format!(
            "{path} 的 schema 是 `{schema}`，不是 `{SCHEMA_QUERY}`"
        )));
    }
    serde_json::from_value(value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是 {SCHEMA_QUERY}：{err}")))
}

fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "查询")?;
    let query = read_query(path)?;
    let violations = query.violations();

    if args.switch("json") {
        let ok = violations.is_empty();
        let text = serde_json::to_string_pretty(&json!({
            "ok": ok,
            "checks": [{
                "name": "query.semantic_contract",
                "ok": ok,
                "details": violations,
            }],
        }))
        .map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
    } else if violations.is_empty() {
        println!("[pass] {path}");
    } else {
        println!("[fail] {}：{} 条违规", path, violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(Fault::Runtime(format!(
            "{path} 有 {} 条违规（见上）",
            violations.len()
        )))
    }
}

fn run_one(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "查询")?;
    let query = read_query(path)?;
    let violations = query.violations();
    if !violations.is_empty() {
        println!("[fail] {}：{} 条违规，拒绝求解", path, violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
        return Err(Fault::Runtime(format!(
            "{path} 不合格：{} 条违规",
            violations.len()
        )));
    }

    let result = solve(&query).map_err(Fault::Runtime)?;
    let after = result.violations_against(&query);
    if !after.is_empty() {
        return Err(Fault::Runtime(format!(
            "结果自检失败（这是 Atlas 的 bug）：{}",
            after.join("；")
        )));
    }

    match args.flag("out") {
        Some(output) => {
            crate::jsonio::write_json(output, &result)?;
            println!("[{}] {output}", result.status.as_str());
        }
        None => {
            let text = serde_json::to_string_pretty(&result)
                .map_err(|err| Fault::Runtime(err.to_string()))?;
            println!("{text}");
        }
    }
    if result.status == QueryStatus::Error {
        let reasons = result
            .outputs
            .iter()
            .filter_map(|item| {
                item.reason
                    .as_ref()
                    .map(|reason| format!("{}：{reason}", item.output))
            })
            .collect::<Vec<_>>()
            .join("；");
        return Err(Fault::Runtime(format!("查询求解失败：{reasons}")));
    }
    Ok(())
}
