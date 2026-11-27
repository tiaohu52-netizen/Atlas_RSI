//! 全规则族杀伤率测量（P4 收口）：`check.measure_killrate`。
//!
//! 为什么在这里而不在 foundry：`foundry.measure_killrate` 只分派 foundry 自己的四个报告族
//! （math / declare / emergent / cast），而「全规则族 vacuous=0」问的是**规则表里的每一条
//! 规则**杀不杀得掉调用方声明的变异。规则表在本 crate，foundry 不能依赖本 crate（会成环），
//! 所以契约（[`atlas_foundry::RuleKillrateRequest`] / [`atlas_foundry::SCHEMA_KILLRATE`]）归
//! foundry，执行归这里。产物仍是既有台账契约，不新造形状，`foundry.killrate_sound` 与
//! `foundry.summarize_killrate` 直接消费。
//!
//! 口径（与 foundry 的台账生产者逐条对齐，不另立一套）：
//! - pointer 在基线产物里不存在 ⇒ `skipped`（夹具不适用，不算空转）；
//! - 注入后任一声明规则报违例 ⇒ `killed`，证据取第一条违例原文；
//! - 注入后全部声明规则安静 ⇒ `vacuous`，检查标识进 `vacuous` 列表点名。
//!
//! **脏基线拒绝**：测量前先跑一遍声明规则集，基线产物本身若不被接受就直接 `Err`。
//! 否则「变异被杀掉」可能只是基线已经在违例，杀伤率是假的。这条前提由生产者强制，
//! 台账契约不内嵌基线产物，所以规则层无法复算它——语料逐条 `source_test` 指向的正例
//! 就是这条前提的可核对证据（`fixtures/killrate/<family>.json`）。
//!
//! 核不发明变异、不硬编码族名单：`rule_ids` 与 `mutations` 全由调用方声明，
//! 未知规则 id 具名拒绝而不是静默跳过。
//!
//! **分组口径**：一份请求 = 一个基线产物 + 适用于它的规则子集 + 该基线上的变异集。
//! 同一族的不同基线（例如 recursion 的轮报告与仪器自述是不同产物）分多份请求，
//! 产出多份台账；`foundry.summarize_killrate` 的逐族账按族**跨报告累加**，所以分组
//! 不影响族级收口判定。语料里每条变异的 `baseline` 字段就是分组依据。

use std::collections::BTreeMap;

use atlas_foundry::{
    killrate_violations, KillrateCheck, KillrateCounts, KillrateReport, RuleKillrateRequest,
    SCHEMA_KILLRATE, SCHEMA_RULE_KILLRATE_REQUEST,
};
use serde_json::Value;

use crate::rules::rule_by_id;

/// 跑一遍声明规则集，返回违例原文（规则 id 前缀，便于点名是哪条规则杀的）。
fn run_rules(rule_ids: &[String], artifact: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for id in rule_ids {
        // 请求校验已确认每个 id 都在表里；这里再取一次是为了不依赖调用顺序。
        if let Some(rule) = rule_by_id(id) {
            for violation in (rule.check)(artifact) {
                out.push(format!("{}: {}", rule.id, violation.message));
            }
        }
    }
    out
}

/// 规则族杀伤率纯生产者：基线 + 调用方声明的变异集 → 既有台账契约，返回前自检。
pub fn measure_rule_killrate(req: RuleKillrateRequest) -> Result<KillrateReport, String> {
    if req.schema != SCHEMA_RULE_KILLRATE_REQUEST {
        return Err(format!(
            "request schema 必须是 `{SCHEMA_RULE_KILLRATE_REQUEST}`，得到 `{}`",
            req.schema
        ));
    }
    if req.family.trim().is_empty() {
        return Err("family 不能为空".into());
    }
    if req.rule_ids.is_empty() {
        return Err("rule_ids 为空：没有声明规则就没有杀伤率证据".into());
    }
    let mut seen_rules = BTreeMap::new();
    for id in &req.rule_ids {
        if id.trim().is_empty() {
            return Err("rule_ids 含空规则 id".into());
        }
        if seen_rules.insert(id.as_str(), ()).is_some() {
            return Err(format!("rule_ids 重复声明规则 `{id}`"));
        }
        if rule_by_id(id).is_none() {
            return Err(format!("rule_ids 含规则表里没有的 id `{id}`（不静默跳过）"));
        }
    }
    if req.artifact.is_null() {
        return Err("artifact 不能为空（必须内嵌基线产物本体）".into());
    }
    if req.report_id.trim().is_empty() {
        return Err("report_id 不能为空".into());
    }
    if req.generator.trim().is_empty() || req.generator_version.trim().is_empty() {
        return Err("generator / generator_version 不能为空".into());
    }
    if req.provenance.trim().is_empty() {
        return Err("provenance 不能为空".into());
    }
    if req.mutations.is_empty() {
        return Err("mutations 为空：没有变异就没有杀伤率证据".into());
    }
    let mut seen_checks = BTreeMap::new();
    for mutation in &req.mutations {
        if mutation.check.trim().is_empty() {
            return Err("mutation.check 不能为空".into());
        }
        if seen_checks.insert(mutation.check.as_str(), ()).is_some() {
            return Err(format!("mutation.check 重复：{}", mutation.check));
        }
        if mutation.family != req.family {
            return Err(format!(
                "mutation `{}` 的 family `{}` 与请求族 `{}` 不一致",
                mutation.check, mutation.family, req.family
            ));
        }
        if mutation.pointer.trim().is_empty() {
            return Err(format!("mutation `{}` 的 pointer 不能为空", mutation.check));
        }
        if mutation.mutation.trim().is_empty() {
            return Err(format!("mutation `{}` 的说明不能为空", mutation.check));
        }
    }

    let baseline = run_rules(&req.rule_ids, &req.artifact);
    if !baseline.is_empty() {
        return Err(format!(
            "基线产物本身不被声明规则集接受，杀伤率无从测量（先修正例或换基线）：{}",
            baseline[0]
        ));
    }

    let mut checks = Vec::new();
    let mut vacuous = Vec::new();
    let (mut killed, mut vacuous_count, mut skipped) = (0u64, 0u64, 0u64);
    for mutation in &req.mutations {
        let mut mutant = req.artifact.clone();
        let applied = mutant
            .pointer_mut(&mutation.pointer)
            .map(|slot| *slot = mutation.replacement.clone());
        let (verdict, detail, evidence) = if applied.is_none() {
            skipped += 1;
            (
                "skipped",
                Some(format!("pointer `{}` 在基线产物里不存在", mutation.pointer)),
                None,
            )
        } else {
            let violations = run_rules(&req.rule_ids, &mutant);
            if violations.is_empty() {
                vacuous_count += 1;
                vacuous.push(mutation.check.clone());
                ("vacuous", None, None)
            } else {
                killed += 1;
                ("killed", None, Some(violations[0].clone()))
            }
        };
        checks.push(KillrateCheck {
            check: mutation.check.clone(),
            family: mutation.family.clone(),
            verdict: verdict.into(),
            mutation: Some(mutation.mutation.clone()),
            detail,
            evidence,
        });
    }
    let mut reports = BTreeMap::new();
    reports.insert(req.family.clone(), req.report_id.clone());
    let report = KillrateReport {
        schema: SCHEMA_KILLRATE.into(),
        generator: req.generator,
        generator_version: req.generator_version,
        reports,
        counts: KillrateCounts {
            checks: checks.len() as u64,
            killed,
            vacuous: vacuous_count,
            skipped,
        },
        checks,
        vacuous,
    };
    let violations = killrate_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(violations.join("; "))
    }
}

#[cfg(test)]
mod tests;