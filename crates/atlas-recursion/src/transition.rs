//! `atlas.state_transition/1`：跨轮状态绑定（递归真正成为递归的那条边）。
//!
//! `chain.rs` 只校验 `prior_report == 上轮 report_digest` 与轮内 `next_state_digest`，
//! **不校验下一轮状态确实由上一轮动作产生**——中间夹带未声明的种群/目标篡改会被放行。
//! 本模块补上：`S_{k+1}` 必须等于 `apply(S_k, A_k, R_k)` 的纯函数重算结果，且 `A_k`
//! 必须等于核从 `S_k` 重算的动作（`next_round(prior).actions`），不能手注入。
//!
//! 回执是外部生产者执行动作后的**实测结果**（不是假设）：只有 `done` 回执改变状态，
//! `failed` / `skipped` 不改变状态但必须带原因。`observed` 不是第二事实源——它永远由
//! 种群轴投影重算，apply 因此不会留下与种群不一致的观测。

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::CapabilityClosure;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::{
    RecursionAction, RecursionRequest, SpecState, TargetState, CANDIDATE_STATUS,
    POPULATION_STATUSES, SCHEMA_RECURSION_REQUEST,
};

/// schema id。
pub const SCHEMA_STATE_TRANSITION: &str = "atlas.state_transition/1";

/// 回执：动作已执行并产出实测结果。
pub const RECEIPT_DONE: &str = "done";
/// 回执：动作执行失败（不改变状态，必须带原因）。
pub const RECEIPT_FAILED: &str = "failed";
/// 回执：动作被跳过（不改变状态，必须带原因）。
pub const RECEIPT_SKIPPED: &str = "skipped";

/// 回执状态白名单。
pub const RECEIPT_STATUSES: [&str; 3] = [RECEIPT_DONE, RECEIPT_FAILED, RECEIPT_SKIPPED];

/// 一条动作回执：外部生产者执行动作后的实测结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionReceipt {
    /// 动作种类（与所回执的动作相同）。
    pub kind: String,
    /// 动作主体（与所回执的动作相同）。
    pub subject: String,
    /// 执行状态（[`RECEIPT_STATUSES`] 之一）。
    pub status: String,
    /// session 产物指针（provenance；done 必填）。
    #[serde(default)]
    pub result_ref: String,
    /// 结果规格（cast_spec / measure_spec / extend_producer 的实测对象）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<SpecState>,
    /// 结果目标量（restore_target 的实测证据状态）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetState>,
    /// 结果能力闭包（extend_capability / refresh_closure 的重算闭包）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closure: Option<CapabilityClosure>,
    /// failed / skipped 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `atlas.state_transition/1` 根对象：一轮跨轮绑定的完整证据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateTransition {
    /// 格式版本。
    pub schema: String,
    /// 递归链 id（与 prior / next 相同）。
    pub id: String,
    /// 本轮轮次（= prior.round + 1 = next.round）。
    pub round: u64,
    /// 上一轮状态 S_k。
    pub prior: RecursionRequest,
    /// 上一轮动作 A_k（必须等于核从 prior 重算的动作）。
    pub actions: Vec<RecursionAction>,
    /// 动作回执 R_k（与动作一一对应）。
    pub receipts: Vec<ActionReceipt>,
    /// 下一轮状态 S_{k+1}（声明值，必须等于 apply 重算）。
    pub next: RecursionRequest,
    /// 上一轮报告摘要（绑定 prior，next.prior_report 必须等于它）。
    pub prior_report_digest: String,
}

/// 跨轮状态转移纯函数：`apply(S_k, A_k, R_k) = S_{k+1}`。
///
/// 只有 `done` 回执改变状态；`observed` 由种群轴投影重算；轮次 +1、`prior_report`
/// 指向上轮报告摘要。结果规范化，与声明的 `next` 逐字节可比。
pub fn apply_transition(
    prior: &RecursionRequest,
    actions: &[RecursionAction],
    receipts: &[ActionReceipt],
    prior_report_digest: &str,
) -> RecursionRequest {
    let mut next = prior.clone();
    let done: BTreeMap<(String, String), &ActionReceipt> = receipts
        .iter()
        .filter(|receipt| receipt.status == RECEIPT_DONE)
        .map(|receipt| ((receipt.kind.clone(), receipt.subject.clone()), receipt))
        .collect();
    for action in actions {
        let Some(receipt) = done.get(&(action.kind.clone(), action.subject.clone())) else {
            continue;
        };
        match action.kind.as_str() {
            "cast_spec" => {
                if let Some(spec) = &receipt.spec {
                    next.candidates.retain(|c| c.spec_id != spec.spec_id);
                    next.population.retain(|p| p.spec_id != spec.spec_id);
                    next.population.push(spec.clone());
                }
            }
            "measure_spec" => {
                if let Some(spec) = &receipt.spec {
                    if let Some(p) = next
                        .population
                        .iter_mut()
                        .find(|p| p.spec_id == spec.spec_id)
                    {
                        p.status = spec.status.clone();
                    }
                }
            }
            "restore_target" => {
                if let Some(target) = &receipt.target {
                    if let Some(t) = next
                        .targets
                        .iter_mut()
                        .find(|t| t.quantity == target.quantity)
                    {
                        t.observed_status = target.observed_status.clone();
                        t.models = target.models;
                    }
                }
            }
            "extend_producer" => {
                if let Some(spec) = &receipt.spec {
                    next.candidates.retain(|c| c.spec_id != spec.spec_id);
                    next.candidates.push(spec.clone());
                }
            }
            "extend_capability" | "refresh_closure" => {
                if let Some(closure) = &receipt.closure {
                    next.closure = Some(closure.clone());
                }
            }
            _ => {}
        }
    }
    // observed 是种群轴的投影，不是第二事实源：按种群重算，保证不一致无处藏身。
    for axis in &mut next.axes {
        let derived: BTreeSet<String> = next
            .population
            .iter()
            .filter_map(|spec| spec.axes.get(&axis.name).cloned())
            .collect();
        axis.observed = derived.into_iter().collect();
    }
    next.round = prior.round + 1;
    next.id = prior.id.clone();
    next.prior_report = Some(prior_report_digest.to_string());
    crate::round::normalize(&next)
}

pub(crate) fn is_digest(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

fn subject_id<'a>(subject: &'a str, prefix: &str) -> Option<&'a str> {
    subject.strip_prefix(prefix)
}

/// 跨轮绑定判定核（规则 `recursion.transition_sound`）。
pub fn transition_violations(transition: &StateTransition) -> Vec<String> {
    let mut out = Vec::new();
    if transition.schema != SCHEMA_STATE_TRANSITION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_STATE_TRANSITION}`，得到 `{}`",
            transition.schema
        ));
    }
    if transition.id.trim().is_empty() {
        out.push("id 不能为空".into());
    }
    if transition.prior.schema != SCHEMA_RECURSION_REQUEST {
        out.push(format!("prior.schema 必须是 `{SCHEMA_RECURSION_REQUEST}`"));
    }
    if transition.next.schema != SCHEMA_RECURSION_REQUEST {
        out.push(format!("next.schema 必须是 `{SCHEMA_RECURSION_REQUEST}`"));
    }
    if transition.round != transition.prior.round + 1 {
        out.push(format!(
            "round={} 必须等于 prior.round+1={}",
            transition.round,
            transition.prior.round + 1
        ));
    }
    if transition.next.round != transition.round {
        out.push(format!(
            "next.round={} 必须等于 round={}",
            transition.next.round, transition.round
        ));
    }
    if transition.next.id != transition.prior.id {
        out.push("next.id 必须等于 prior.id（同一递归链）".into());
    }
    if transition.id != transition.prior.id {
        out.push("id 必须等于 prior.id（同一递归链）".into());
    }
    if !is_digest(&transition.prior_report_digest) {
        out.push("prior_report_digest 不是 sha256 摘要".into());
    }
    if transition.next.prior_report.as_deref() != Some(transition.prior_report_digest.as_str()) {
        out.push("next.prior_report 必须等于 prior_report_digest（链向前绑定）".into());
    }

    // 动作必须由核从 prior 重算，不能手注入。
    let kernel_actions = crate::round::next_round(&transition.prior).actions;
    if canonical(&kernel_actions) != canonical(&transition.actions) {
        out.push("动作序列必须等于 next_round(prior).actions（核重算），不能手注入或篡改".into());
    }

    // 回执与动作一一对应（双射），无孤儿、无重复。
    let mut action_keys: BTreeMap<(String, String), usize> = BTreeMap::new();
    for action in &transition.actions {
        *action_keys
            .entry((action.kind.clone(), action.subject.clone()))
            .or_default() += 1;
    }
    let mut receipt_keys: BTreeMap<(String, String), usize> = BTreeMap::new();
    for receipt in &transition.receipts {
        *receipt_keys
            .entry((receipt.kind.clone(), receipt.subject.clone()))
            .or_default() += 1;
    }
    for (key, count) in &action_keys {
        if *count > 1 {
            out.push(format!("动作 `{}:{}` 重复", key.0, key.1));
        }
        if !receipt_keys.contains_key(key) {
            out.push(format!(
                "动作 `{}:{}` 没有回执（执行结果必须留痕）",
                key.0, key.1
            ));
        }
    }
    for (key, count) in &receipt_keys {
        if *count > 1 {
            out.push(format!("回执 `{}:{}` 重复", key.0, key.1));
        }
        if !action_keys.contains_key(key) {
            out.push(format!(
                "回执 `{}:{}` 没有对应动作（孤儿回执）",
                key.0, key.1
            ));
        }
    }

    // 回执结构：状态白名单、原因、实测结果与主体一致。
    for receipt in &transition.receipts {
        let label = format!("receipt[{}:{}]", receipt.kind, receipt.subject);
        if !RECEIPT_STATUSES.contains(&receipt.status.as_str()) {
            out.push(format!("{label}: 未知 status `{}`", receipt.status));
            continue;
        }
        if receipt.status != RECEIPT_DONE {
            if receipt
                .reason
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                out.push(format!("{label}: status={} 必须带 reason", receipt.status));
            }
            continue;
        }
        if receipt.result_ref.trim().is_empty() {
            out.push(format!(
                "{label}: status=done 必须带 result_ref（provenance）"
            ));
        }
        match receipt.kind.as_str() {
            "cast_spec" | "measure_spec" | "extend_producer" => {
                let Some(spec) = &receipt.spec else {
                    out.push(format!("{label}: {} 的 done 回执必须带 spec", receipt.kind));
                    continue;
                };
                if subject_id(&receipt.subject, "spec:") != Some(spec.spec_id.as_str()) {
                    out.push(format!(
                        "{label}: spec.spec_id `{}` 与主体不一致",
                        spec.spec_id
                    ));
                }
                if receipt.kind == "extend_producer" {
                    if spec.status != CANDIDATE_STATUS {
                        out.push(format!(
                            "{label}: extend_producer 的 spec 状态必须是 `{CANDIDATE_STATUS}`"
                        ));
                    }
                } else if !POPULATION_STATUSES.contains(&spec.status.as_str()) {
                    out.push(format!(
                        "{label}: spec 状态 `{}` 不在种群状态白名单",
                        spec.status
                    ));
                }
            }
            "restore_target" => {
                let Some(target) = &receipt.target else {
                    out.push(format!("{label}: restore_target 的 done 回执必须带 target"));
                    continue;
                };
                if subject_id(&receipt.subject, "target:") != Some(target.quantity.as_str()) {
                    out.push(format!(
                        "{label}: target.quantity `{}` 与主体不一致",
                        target.quantity
                    ));
                }
            }
            "extend_capability" | "refresh_closure" => {
                if receipt.closure.is_none() {
                    out.push(format!(
                        "{label}: {} 的 done 回执必须带 closure",
                        receipt.kind
                    ));
                }
            }
            other => out.push(format!("{label}: 未知动作种类 `{other}`")),
        }
    }

    // 跨轮绑定核心：next 必须等于 apply 重算。
    let recomputed = apply_transition(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
    if canonical(&recomputed) != canonical(&crate::round::normalize(&transition.next)) {
        out.push(
            "next 状态必须等于 apply(prior, actions, receipts) 的重算结果（跨轮状态绑定，不能夹带篡改）"
                .into(),
        );
    }
    out
}

/// 转移摘要：绑定 prior 摘要、动作序列与回执序列（供链规则引用）。
pub fn transition_digest(transition: &StateTransition) -> String {
    sha256_text(&format!(
        "{}|{}|{}",
        canonical(&transition.prior),
        canonical(&transition.actions),
        canonical(&transition.receipts)
    ))
}

#[cfg(test)]
mod tests;
