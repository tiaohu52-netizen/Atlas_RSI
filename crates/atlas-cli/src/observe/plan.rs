//! `atlas observe plan`：规范化与预算切分。
//!
//! 这不是「生成计划」（那是 `atlas selfmeasure plan`），也不是作业图
//! （那是 `atlas plan`）。它只做两件事：把默认值显式化，以及按预算裁节点。
//!
//! 裁掉的节点**必须看得见**：静默缩小计划等于悄悄改掉「穷尽」的含义，
//! 所以截断一律写进 `meta.truncated` 与 `meta.dropped_nodes`
//! （与 selfmeasure 的 `dropped` 同一条纪律）。

use std::collections::BTreeSet;

use atlas_observe::ObservationPlan;
use serde_json::Value;

use super::{all_violations, print_violations, read_plan};
use crate::{Args, Fault};

pub(super) fn plan(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "观测计划")?;
    let mut plan = read_plan(path)?;
    let violations = all_violations(&plan);
    if !violations.is_empty() {
        print_violations(&violations);
        return Err(Fault::Runtime(format!(
            "{path} 不合格：{} 条违规，拒绝规范化",
            violations.len()
        )));
    }

    let only: Option<BTreeSet<String>> = args.flag("only").map(|raw| {
        raw.split(',')
            .map(|item| item.trim().to_string())
            .filter(|item| !item.is_empty())
            .collect()
    });
    let max_nodes: Option<u64> = match args.flag("max-nodes") {
        Some(_) => Some(args.number("max-nodes", "≥ 1 的整数")?),
        None => None,
    };
    if let Some(limit) = max_nodes {
        if limit < 1 {
            return Err(Fault::Usage(
                "--max-nodes 必须是 ≥ 1 的整数（阈值：至少保留 1 个节点）".to_string(),
            ));
        }
    }

    let total = plan.nodes.len();
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    for (index, node) in plan.nodes.drain(..).enumerate() {
        let selected = only.as_ref().map(|ids| ids.contains(&node.id)).unwrap_or(true);
        let within_budget = max_nodes.map(|limit| (index as u64) < limit).unwrap_or(true);
        if selected && within_budget {
            kept.push(node);
            continue;
        }
        let reason = if selected { "max_nodes" } else { "not_selected" };
        dropped.push(serde_json::json!({"id": node.id, "reason": reason}));
    }
    plan.nodes = kept;
    if !dropped.is_empty() {
        plan.meta.insert("truncated".to_string(), Value::Bool(true));
        plan.meta
            .insert("dropped_nodes".to_string(), Value::Array(dropped));
    }
    plan.meta
        .insert("planned_nodes".to_string(), Value::from(total as u64));

    // 规范化：序列化一次再解析回来，默认值（mode / phase / capture / every /
    // window / kind）就显式落到文件里，读的人不必再查 schema 才知道默认是什么。
    let value = serde_json::to_value(&plan)
        .map_err(|err| Fault::Runtime(format!("计划规范化失败：{err}")))?;
    let normalized: ObservationPlan = serde_json::from_value(value)
        .map_err(|err| Fault::Runtime(format!("计划规范化后无法解析：{err}")))?;

    match args.flag("out") {
        Some(out) => {
            crate::jsonio::write_json(out, &normalized)?;
            println!(
                "[ok] {}（{} 节点；原计划 {} 节点，裁掉 {}）",
                out,
                normalized.nodes.len(),
                total,
                plan.meta
                    .get("dropped_nodes")
                    .and_then(|value| value.as_array())
                    .map(|items| items.len())
                    .unwrap_or(0)
            );
        }
        None if args.switch("json") => println!(
            "{}",
            serde_json::to_string_pretty(&normalized).unwrap_or_else(|_| "{}".to_string())
        ),
        None => println!(
            "[ok] {}（{} 节点）",
            normalized.id,
            normalized.nodes.len()
        ),
    }
    Ok(())
}
