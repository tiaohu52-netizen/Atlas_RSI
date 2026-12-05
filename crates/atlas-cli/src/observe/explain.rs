//! `atlas observe explain`：只读解释。
//!
//! 回答的是「这份计划会怎么被执行」：每个节点落到哪个目标、属于哪一级、
//! 有哪些 sink、每个端口被谁消费、有没有登记为最终输出。
//! 它不写文件、不跑模型，也不需要 GPU。

use std::collections::{BTreeMap, BTreeSet};

use atlas_observe::{closure_violations, ObservationPlan, RULE_ORPHAN};
use serde_json::Value;

use super::{all_violations, closure, print_violations, read_plan};
use crate::{Args, Fault};

pub(super) fn explain(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "观测计划")?;
    let plan = read_plan(path)?;

    // 谁消费了哪个端口：与闭包规则同一份数据，解释里也要能看见。
    // `NodeArg.output` 为空表示「被引用节点的唯一输出」；被引用节点不存在或有多个端口时，
    // 这条引用落不到具体端口 —— 那是消费方未知，不是 0。
    let mut sole_port: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for node in &plan.nodes {
        let only = match node.outputs.as_slice() {
            [only] => Some(only.name.as_str()),
            _ => None,
        };
        sole_port.insert(node.id.as_str(), only);
    }
    let mut consumers: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
    let mut unknown: BTreeSet<&str> = BTreeSet::new();
    for node in &plan.nodes {
        for arg in &node.args {
            let Some(source) = arg.node.as_deref() else {
                continue;
            };
            let port = if arg.output.trim().is_empty() {
                match sole_port.get(source).copied().flatten() {
                    Some(name) => name,
                    None => {
                        unknown.insert(source);
                        continue;
                    }
                }
            } else {
                arg.output.as_str()
            };
            consumers.entry((source, port)).or_default().push(node.id.as_str());
        }
    }
    let registered = registered_primary(&plan);

    let mut nodes = Vec::new();
    for node in &plan.nodes {
        let ports: Vec<Value> = node
            .outputs
            .iter()
            .map(|port| {
                let consumed = if unknown.contains(node.id.as_str()) {
                    Value::Null
                } else {
                    serde_json::json!(consumers
                        .get(&(node.id.as_str(), port.name.as_str()))
                        .cloned()
                        .unwrap_or_default())
                };
                let is_registered = registered.contains(&format!("{}#{}", node.id, port.name))
                    || registered.contains(&node.id);
                serde_json::json!({
                    "name": port.name,
                    "kind": port.kind.as_str(),
                    "unit": port.identity.as_ref().map(|id| id.unit.as_str().to_string()),
                    "estimator": port.identity.as_ref().map(|id| id.estimator.clone()),
                    "consumed_by": consumed,
                    "registered": is_registered,
                })
            })
            .collect();
        nodes.push(serde_json::json!({
            "id": node.id,
            "op": node.op,
            "level": node.level.as_str(),
            "mode": node.mode.as_str(),
            "phase": node.phase.as_str(),
            "capture": node.capture.as_str(),
            "every": node.every,
            "window": node.window,
            "target": node.target.as_ref().map(|target| target.locator()),
            "sampling": node.sampling.as_ref().map(|policy| serde_json::json!({
                "method": policy.method,
                "count": policy.count,
                "seed": policy.seed,
                "stopping": policy.stopping,
            })),
            "state": node.state.as_ref().map(|state| serde_json::json!({
                "id": state.id,
                "dtype": state.dtype,
                "shape": state.shape,
                "version": state.version,
                "checkpoint": state.checkpoint,
            })),
            "cost": node.cost.as_ref().map(|cost| serde_json::json!({
                "estimated": cost.estimated,
                "unit": cost.unit,
                "basis": cost.basis,
                "budget": cost.budget,
            })),
            "ports": ports,
        }));
    }

    let closure_items = closure(&plan);
    let violations = all_violations(&plan);
    let orphans: Vec<String> = closure_violations(&plan)
        .into_iter()
        .filter(|item| item.rule == RULE_ORPHAN)
        .map(|item| item.subject)
        .collect();

    if args.switch("json") {
        let doc = serde_json::json!({
            "plan": plan.id,
            "model": plan.model,
            "nodes": nodes,
            "orphans": orphans,
            "violations": violations,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "【观测计划】{} ｜ 模型 {} ｜ {} 节点",
            plan.id,
            plan.model.as_deref().unwrap_or("-"),
            plan.nodes.len()
        );
        for node in &nodes {
            println!(
                "  {:<22} {:<8} {:<9} {:<9} {:<11} {}",
                node["id"].as_str().unwrap_or(""),
                node["level"].as_str().unwrap_or(""),
                node["mode"].as_str().unwrap_or(""),
                node["phase"].as_str().unwrap_or(""),
                node["capture"].as_str().unwrap_or(""),
                node["target"].as_str().unwrap_or("(离线派生)")
            );
            for port in node["ports"].as_array().into_iter().flatten() {
                let consumed = match port["consumed_by"].as_array() {
                    Some(items) => items.len().to_string(),
                    None => "未知".to_string(),
                };
                println!(
                    "      {:<14} {:<9} 消费方 {} 登记 {}",
                    port["name"].as_str().unwrap_or(""),
                    port["kind"].as_str().unwrap_or(""),
                    consumed,
                    if port["registered"].as_bool().unwrap_or(false) {
                        "是"
                    } else {
                        "否"
                    }
                );
            }
        }
        print_violations(&closure_items);
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(Fault::Runtime(format!(
            "{} 条观测计划违规（报告已打印）",
            violations.len()
        )))
    }
}

/// 计划 `meta.primary_outputs` 里登记的最终输出（`节点id` 或 `节点id#端口名`）。
fn registered_primary(plan: &ObservationPlan) -> BTreeSet<String> {
    plan.meta
        .get("primary_outputs")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(|text| text.to_string()))
                .collect()
        })
        .unwrap_or_default()
}
