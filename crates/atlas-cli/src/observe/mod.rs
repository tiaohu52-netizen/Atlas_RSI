//! `atlas observe`：嵌入式观测层的唯一入口。
//!
//! 观测不是第二套入口：它是同一个 `atlas` 二进制下的子命令，契约由
//! `atlas-observe` 拥有，schema 走 `atlas-registry` 的同一张表。
//!
//! 四个动作，各自只做一件事（每个动作一个子模块，便于单独阅读与测试）：
//!
//! - `check <计划.json>`：契约 + 图闭包（旁路 sink 合法）；
//! - `plan <计划.json>`：**规范化与预算切分**（不是生成计划，也不是作业图）；
//! - `explain <计划.json>`：只读解释——每个节点落到哪个目标、哪一级、哪些 sink；
//! - `record <计划.json> --events <事件.ndjson>`：把 worker 事件流逐行校验并
//!   聚合成 `atlas.observation/1`。
//!
//! 三个 `plan` 的划界（写进 USAGE 是必须的，否则又是入口混淆）：
//!
//! | 入口 | 输入 | 产物 |
//! | --- | --- | --- |
//! | `atlas plan` | 模型 spec | `atlas.plan/1` 作业图（跑哪些探针、哪些命中缓存） |
//! | `atlas selfmeasure plan` | 声明 v3/v4 | `atlas.observation_plan/1`（模型自报能算什么） |
//! | `atlas observe plan` | `atlas.observation_graph/1` | 同一契约的规范化 / 截断版本 |
//!
//! 退出码与整个 CLI 一致：0 成功 / 1 运行失败 / 2 用法错。

mod check;
mod explain;
mod plan;
mod record;

use atlas_observe::{closure_violations, ObservationPlan, SCHEMA_OBSERVATION_GRAPH};
use serde_json::Value;

use crate::Fault;

/// 子命令用法。
const USAGE: &str = "\
atlas observe —— 嵌入式观测层（atlas.observation_graph/1 → atlas.observation/1）
用法：
  atlas observe check <计划.json> [--json] [--no-closure]
        契约 + 图闭包校验：节点 id / 目标 / 级别 / 采样 / 状态 / 成本，以及旁路 sink
        --no-closure 只查结构，不查「值有没有人用」
  atlas observe plan <计划.json> [--out <规范化.json>] [--only id,id] [--max-nodes N] [--json]
        规范化（默认值显式化）与预算切分；被裁掉的节点写进 meta.dropped_nodes，不静默消失
  atlas observe explain <计划.json> [--json]
        只读解释：每个节点落到哪个目标、哪一级、哪些 sink、缺什么
  atlas observe record <计划.json> --events <事件.ndjson> [--out <观测.json>] [--json] [--strict]
        逐行校验 worker 事件并聚合成 atlas.observation/1；整体状态由记录推出
        --strict 时任何非 ok 终态也返回 1（给 CI 用）

退出码：0 成功 / 1 运行失败（违规或 error 记录）/ 2 用法错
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
        "check" => check::check(&argv[1..]),
        "plan" => plan::plan(&argv[1..]),
        "explain" => explain::explain(&argv[1..]),
        "record" => record::record(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 observe 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

/// 读一份观测计划；schema 不认识就走用法错，不猜。
fn read_plan(path: &str) -> Result<ObservationPlan, Fault> {
    let value: Value = crate::jsonio::read_json(path)?;
    let schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or_default();
    if schema != SCHEMA_OBSERVATION_GRAPH {
        return Err(Fault::Usage(format!(
            "{path} 的 schema 是 `{schema}`，不是 `{SCHEMA_OBSERVATION_GRAPH}`"
        )));
    }
    serde_json::from_value(value)
        .map_err(|err| Fault::Runtime(format!("{path}：观测计划无法解析：{err}")))
}

/// 结构违规（契约层）。
fn structural(plan: &ObservationPlan) -> Vec<String> {
    plan.violation_messages()
}

/// 图闭包违规（旁路 sink 合法，只有 primary 需要消费方）。
fn closure(plan: &ObservationPlan) -> Vec<String> {
    closure_violations(plan)
        .into_iter()
        .map(|item| item.to_string())
        .collect()
}

fn all_violations(plan: &ObservationPlan) -> Vec<String> {
    let mut out = structural(plan);
    out.extend(closure(plan));
    out
}

fn print_violations(items: &[String]) {
    for item in items {
        println!("  FAIL  {item}");
    }
}
