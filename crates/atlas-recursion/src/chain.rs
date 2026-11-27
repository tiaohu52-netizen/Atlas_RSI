//! `atlas.foundry_recursion_chain/1`：多轮递归链的契约与判定。
//!
//! 单轮报告由 `recursion.round_sound` 复算；这条规则补上**轮与轮之间**的部分：
//! 每轮必须内嵌完整报告，规则才能独立重算三个摘要、比较相邻轮次的
//! `prior_report` 与 `report_digest`，并确认 `next_state_digest` 确实绑定到
//! 下一轮之前的状态。没有内嵌报告的链只是路径清单，不能证明连续性。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::{RecursionReport, RecursionReport2};

/// schema id。
pub const SCHEMA_FOUNDRY_CHAIN: &str = "atlas.foundry_recursion_chain/1";

/// 链计数。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChainCounts {
    /// 轮数。
    pub rounds: u64,
    /// 收敛轮数。
    pub converged: u64,
}

/// 链上的一轮。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChainRound {
    /// 轮次（从 1 开始，严格递增）。
    pub round: u64,
    /// 请求文件路径（人可读）。
    pub request: String,
    /// 报告文件路径（人可读）。
    pub report_ref: String,
    /// 请求摘要（必须等于内嵌报告里的重算值）。
    pub request_digest: String,
    /// 报告摘要。
    pub report_digest: String,
    /// 下一状态摘要。
    pub next_state_digest: String,
    /// 缺口种类（按报告顺序）。
    pub gaps: Vec<String>,
    /// 动作条数。
    pub actions: u64,
    /// 本轮是否收敛。
    pub converged: bool,
    /// 内嵌的完整报告；规则靠它重算，而不是信任上面四个摘要。
    #[serde(default)]
    pub report: Option<RecursionReport>,
}

/// `atlas.foundry_recursion_chain/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionChain {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 计数。
    pub counts: ChainCounts,
    /// 产者声明的连续性；必须与规则重算一致。
    pub chain_linked: bool,
    /// 逐轮。
    pub rounds: Vec<ChainRound>,
}

fn is_digest(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

/// 链判定核。
pub fn chain_violations(chain: &RecursionChain) -> Vec<String> {
    let mut out = Vec::new();
    if chain.schema != SCHEMA_FOUNDRY_CHAIN {
        out.push(format!(
            "schema 必须是 `{SCHEMA_FOUNDRY_CHAIN}`，得到 `{}`",
            chain.schema
        ));
    }
    if chain.generator.trim().is_empty() || chain.generator_version.trim().is_empty() {
        out.push("generator / generator_version 不能为空".into());
    }
    if chain.counts.rounds as usize != chain.rounds.len() {
        out.push(format!(
            "counts.rounds={} 与 rounds.len()={} 不一致",
            chain.counts.rounds,
            chain.rounds.len()
        ));
    }
    if chain.rounds.is_empty() {
        out.push("rounds 为空：没有链就没有递归证据".into());
    }
    let mut linked = true;
    let mut converged = 0u64;
    let mut previous_report: Option<&str> = None;
    for (index, entry) in chain.rounds.iter().enumerate() {
        let label = format!("round[{}]", entry.round);
        if entry.round != (index as u64) + 1 {
            out.push(format!("{label}: 轮次必须是 {}（从 1 连续）", index + 1));
        }
        if !is_digest(&entry.request_digest) {
            out.push(format!("{label}: request_digest 不是 sha256 摘要"));
        }
        if !is_digest(&entry.report_digest) {
            out.push(format!("{label}: report_digest 不是 sha256 摘要"));
        }
        if !is_digest(&entry.next_state_digest) {
            out.push(format!("{label}: next_state_digest 不是 sha256 摘要"));
        }
        let Some(report) = &entry.report else {
            out.push(format!(
                "{label}: 缺少内嵌报告——链规则无法复算摘要与相邻轮次绑定"
            ));
            continue;
        };
        if report.round != entry.round {
            out.push(format!(
                "{label}: 内嵌报告轮次 {} 与链轮次 {} 不一致",
                report.round, entry.round
            ));
        }
        if report.request.round != entry.round {
            out.push(format!(
                "{label}: 内嵌请求轮次 {} 与链轮次 {} 不一致",
                report.request.round, entry.round
            ));
        }
        let request_digest = sha256_text(&canonical(&report.request));
        if request_digest != report.request_digest {
            out.push(format!(
                "{label}: 内嵌请求重算摘要 {request_digest} 与报告 {} 不一致",
                report.request_digest
            ));
        }
        if request_digest != entry.request_digest {
            out.push(format!(
                "{label}: 内嵌请求重算摘要 {request_digest} 与链记录 {} 不一致",
                entry.request_digest
            ));
        }
        let mut copy = report.clone();
        copy.report_digest.clear();
        let report_digest = sha256_text(&canonical(&copy));
        if report_digest != report.report_digest {
            out.push(format!(
                "{label}: 报告重算摘要 {report_digest} 与内嵌 {} 不一致",
                report.report_digest
            ));
        }
        if report_digest != entry.report_digest {
            out.push(format!(
                "{label}: 报告重算摘要 {report_digest} 与链记录 {} 不一致",
                entry.report_digest
            ));
        }
        let next_state = sha256_text(&format!(
            "{}|{}",
            report.request_digest,
            canonical(&report.actions)
        ));
        if next_state != report.next_state_digest {
            out.push(format!(
                "{label}: next_state_digest 不是「请求摘要 + 动作序列」的摘要（声明 {}，重算 {next_state}）",
                report.next_state_digest
            ));
        }
        if next_state != entry.next_state_digest {
            out.push(format!(
                "{label}: next_state_digest 与链记录 {} 不一致",
                entry.next_state_digest
            ));
        }
        let gaps: Vec<String> = report.gaps.iter().map(|gap| gap.kind.clone()).collect();
        if gaps != entry.gaps {
            out.push(format!(
                "{label}: 缺口种类 {:?} 与内嵌报告 {:?} 不一致",
                entry.gaps, gaps
            ));
        }
        if entry.actions != report.actions.len() as u64 {
            out.push(format!(
                "{label}: actions={} 与内嵌报告 {} 不一致",
                entry.actions,
                report.actions.len()
            ));
        }
        if entry.converged != report.convergence.converged {
            out.push(format!("{label}: converged 与内嵌报告不一致"));
        }
        if entry.converged {
            converged += 1;
        }
        match (index, &report.request.prior_report) {
            (0, Some(prior)) => {
                linked = false;
                out.push(format!(
                    "{label}: 第 1 轮不能有 prior_report（得到 {prior}）"
                ));
            }
            (0, None) => {}
            (_, None) => {
                linked = false;
                out.push(format!("{label}: 缺少 prior_report，链在此断开"));
            }
            (_, Some(prior)) => match previous_report {
                Some(previous) if prior == previous => {}
                Some(previous) => {
                    linked = false;
                    out.push(format!(
                        "{label}: prior_report={prior} 与上一轮报告摘要 {previous} 不一致"
                    ));
                }
                None => {
                    linked = false;
                    out.push(format!(
                        "{label}: 上一轮缺少报告摘要，无法验证 prior_report"
                    ));
                }
            },
        }
        previous_report = Some(report.report_digest.as_str());
    }
    if chain.chain_linked != linked {
        out.push(format!(
            "chain_linked={} 与重算的连续性 {linked} 不一致",
            chain.chain_linked
        ));
    }
    if chain.counts.converged != converged {
        out.push(format!(
            "counts.converged={} 与逐轮统计 {converged} 不一致",
            chain.counts.converged
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// /2 跨层链：每一轮内嵌完整 report/2，规则独立重算摘要与相邻轮次绑定。
// ---------------------------------------------------------------------------

/// /2 链 schema id（新 id，不给同 id 第二份形状）。
pub const SCHEMA_FOUNDRY_CHAIN_2: &str = "atlas.foundry_recursion_chain/2";

/// /2 链上的一轮。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChainRound2 {
    /// 轮次（从 1 开始，严格递增）。
    pub round: u64,
    /// 请求文件路径（人可读）。
    pub request: String,
    /// 报告文件路径（人可读）。
    pub report_ref: String,
    /// 请求摘要（必须等于内嵌报告里的重算值）。
    pub request_digest: String,
    /// 报告摘要。
    pub report_digest: String,
    /// 下一状态摘要。
    pub next_state_digest: String,
    /// 缺口种类（按报告顺序）。
    pub gaps: Vec<String>,
    /// 动作条数。
    pub actions: u64,
    /// 本轮是否收敛。
    pub converged: bool,
    /// 内嵌的完整 /2 报告；规则靠它重算，而不是信任上面四个摘要。
    #[serde(default)]
    pub report: Option<RecursionReport2>,
}

/// `atlas.foundry_recursion_chain/2` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionChain2 {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 计数。
    pub counts: ChainCounts,
    /// 产者声明的连续性；必须与规则重算一致。
    pub chain_linked: bool,
    /// 逐轮。
    pub rounds: Vec<ChainRound2>,
}

/// /2 链判定核（规则 `recursion.chain_sound_2`）：逐轮内嵌 report/2 复算 +
/// prior_report 链向前绑定。
pub fn chain_violations_2(chain: &RecursionChain2) -> Vec<String> {
    let mut out = Vec::new();
    if chain.schema != SCHEMA_FOUNDRY_CHAIN_2 {
        out.push(format!(
            "schema 必须是 `{SCHEMA_FOUNDRY_CHAIN_2}`，得到 `{}`",
            chain.schema
        ));
    }
    if chain.generator.trim().is_empty() || chain.generator_version.trim().is_empty() {
        out.push("generator / generator_version 不能为空".into());
    }
    if chain.counts.rounds as usize != chain.rounds.len() {
        out.push(format!(
            "counts.rounds={} 与 rounds.len()={} 不一致",
            chain.counts.rounds,
            chain.rounds.len()
        ));
    }
    if chain.rounds.is_empty() {
        out.push("rounds 为空：没有链就没有递归证据".into());
    }
    let mut linked = true;
    let mut converged = 0u64;
    let mut previous_report: Option<&str> = None;
    for (index, entry) in chain.rounds.iter().enumerate() {
        let label = format!("round[{}]", entry.round);
        if entry.round != (index as u64) + 1 {
            out.push(format!("{label}: 轮次必须是 {}（从 1 连续）", index + 1));
        }
        if !is_digest(&entry.request_digest) {
            out.push(format!("{label}: request_digest 不是 sha256 摘要"));
        }
        if !is_digest(&entry.report_digest) {
            out.push(format!("{label}: report_digest 不是 sha256 摘要"));
        }
        if !is_digest(&entry.next_state_digest) {
            out.push(format!("{label}: next_state_digest 不是 sha256 摘要"));
        }
        let Some(report) = &entry.report else {
            out.push(format!(
                "{label}: 缺少内嵌 /2 报告——链规则无法复算摘要与相邻轮次绑定"
            ));
            continue;
        };
        if report.round != entry.round {
            out.push(format!(
                "{label}: 内嵌报告轮次 {} 与链轮次 {} 不一致",
                report.round, entry.round
            ));
        }
        if report.request.round != entry.round {
            out.push(format!(
                "{label}: 内嵌请求轮次 {} 与链轮次 {} 不一致",
                report.request.round, entry.round
            ));
        }
        let request_digest = sha256_text(&canonical(&report.request));
        if request_digest != report.request_digest {
            out.push(format!(
                "{label}: 内嵌请求重算摘要 {request_digest} 与报告 {} 不一致",
                report.request_digest
            ));
        }
        if request_digest != entry.request_digest {
            out.push(format!(
                "{label}: 内嵌请求重算摘要 {request_digest} 与链记录 {} 不一致",
                entry.request_digest
            ));
        }
        let mut copy = report.clone();
        copy.report_digest.clear();
        let report_digest = sha256_text(&canonical(&copy));
        if report_digest != report.report_digest {
            out.push(format!(
                "{label}: 报告重算摘要 {report_digest} 与内嵌 {} 不一致",
                report.report_digest
            ));
        }
        if report_digest != entry.report_digest {
            out.push(format!(
                "{label}: 报告重算摘要 {report_digest} 与链记录 {} 不一致",
                entry.report_digest
            ));
        }
        let next_state = sha256_text(&format!(
            "{}|{}",
            report.request_digest,
            canonical(&report.actions)
        ));
        if next_state != report.next_state_digest {
            out.push(format!(
                "{label}: next_state_digest 不是「请求摘要 + 动作序列」的摘要（声明 {}，重算 {next_state}）",
                report.next_state_digest
            ));
        }
        if next_state != entry.next_state_digest {
            out.push(format!(
                "{label}: next_state_digest 与链记录 {} 不一致",
                entry.next_state_digest
            ));
        }
        let gaps: Vec<String> = report.gaps.iter().map(|gap| gap.kind.clone()).collect();
        if gaps != entry.gaps {
            out.push(format!(
                "{label}: 缺口种类 {:?} 与内嵌报告 {:?} 不一致",
                entry.gaps, gaps
            ));
        }
        if entry.actions != report.actions.len() as u64 {
            out.push(format!(
                "{label}: actions={} 与内嵌报告 {} 不一致",
                entry.actions,
                report.actions.len()
            ));
        }
        if entry.converged != report.convergence.converged {
            out.push(format!("{label}: converged 与内嵌报告不一致"));
        }
        if entry.converged {
            converged += 1;
        }
        match (index, &report.request.prior_report) {
            (0, Some(prior)) => {
                linked = false;
                out.push(format!(
                    "{label}: 第 1 轮不能有 prior_report（得到 {prior}）"
                ));
            }
            (0, None) => {}
            (_, None) => {
                linked = false;
                out.push(format!("{label}: 缺少 prior_report，链在此断开"));
            }
            (_, Some(prior)) => match previous_report {
                Some(previous) if prior == previous => {}
                Some(previous) => {
                    linked = false;
                    out.push(format!(
                        "{label}: prior_report={prior} 与上一轮报告摘要 {previous} 不一致"
                    ));
                }
                None => {
                    linked = false;
                    out.push(format!(
                        "{label}: 上一轮缺少报告摘要，无法验证 prior_report"
                    ));
                }
            },
        }
        previous_report = Some(report.report_digest.as_str());
    }
    if chain.chain_linked != linked {
        out.push(format!(
            "chain_linked={} 与重算的连续性 {linked} 不一致",
            chain.chain_linked
        ));
    }
    if chain.counts.converged != converged {
        out.push(format!(
            "counts.converged={} 与逐轮统计 {converged} 不一致",
            chain.counts.converged
        ));
    }
    out
}

#[cfg(test)]
mod tests;
