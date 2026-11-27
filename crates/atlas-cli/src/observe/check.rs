//! `atlas observe check`：契约 + 图闭包。
//!
//! 两个检查刻意可以分开跑：`--no-closure` 只查「计划自不自洽」，不查
//! 「值有没有人用」。结构错与接线错是两类问题，混在一起排查会更慢。

use super::{closure, print_violations, read_plan, structural};
use crate::{Args, Fault};

pub(super) fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json", "no-closure"])?;
    let path = args.at(0, "观测计划")?;
    let plan = read_plan(path)?;
    let mut violations = structural(&plan);
    if !args.switch("no-closure") {
        violations.extend(closure(&plan));
    }
    if args.switch("json") {
        let doc = serde_json::json!({
            "ok": violations.is_empty(),
            "plan": plan.id,
            "nodes": plan.nodes.len(),
            "violations": violations,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
        );
    } else if violations.is_empty() {
        println!(
            "[ok] {}：{} 个观测节点，闭包与旁路规则通过",
            plan.id,
            plan.nodes.len()
        );
    } else {
        print_violations(&violations);
        println!("[fail] {} 条违规", violations.len());
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(Fault::Runtime(format!(
            "{} 条观测计划违规",
            violations.len()
        )))
    }
}
