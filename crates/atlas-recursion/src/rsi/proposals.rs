//! 能力规划做提案来源：把全 catalog 闭包的债务台账排成 improver 可消费的有序提案。
//!
//! RSI 要消费全部 Atlas 能力，提案空间就不能只是公式库——它必须张成整个组件目录
//! （313 个 operation）的能力闭包。本模块从一份 [`CapabilityClosureRequest`] 重算债务台账
//! （[`inventory_debts`]），再把每张工单排成一条**带优先级的补救提案**：
//!
//! - 工程债（建生产者）排最前：补一条生产者边就在内部扩大能力面，不需要外部测量；
//! - 参照 / 界债其次：补参照或算出精确数学边界，也是内部可完成的正面答案；
//! - 事实债（取数）排最后：需要真实模型前向（P3），是外部测量半环。
//!
//! 同级之内按「解锁下游 schema 数」降序——先补杠杆最大的缺口。每条提案都绑定
//! `atlas.action_registry/1` 里登记的动作种类与处理者，并携带 `authority = proposal`：
//! **外部执行永远断开**（项目约束），基座只生成排序提案，不自主执行外部测量 / 改权重。
//!
//! 报告内嵌请求与台账，[`proposals_violations`] 重跑并逐字段比对；手改排序 / 动作 /
//! 权威 / 摘要都会被抓出来。

use std::collections::BTreeMap;

use atlas_capability::{CapabilityClosureRequest, SCHEMA_CLOSURE_REQUEST};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::proposal::{
    improvement_proposal_violations, ImprovementProposal, IMPROVEMENT_AUTHORITY,
    SCHEMA_IMPROVEMENT_PROPOSAL, TARGET_KERNEL,
};
use crate::registry::{builtin_action_kinds, builtin_registry, CATEGORY_ACTION};
use crate::rsi::debt::{
    inventory_debts, DebtLedger, DEBT_MISSING, DEBT_NEEDS_BACKEND, DEBT_UNDETERMINED,
    RESOLVE_BOUNDARY, RESOLVE_BUILD_PRODUCER, RESOLVE_MEASURE, RESOLVE_REFERENCE,
};

/// 提案报告契约 id。
pub const SCHEMA_RSI_PROPOSALS: &str = "atlas.rsi_proposals/1";

/// 外部执行永远断开：提案的权威永远是 `proposal`，不是执行。
pub const PROPOSAL_AUTHORITY: &str = "proposal";

/// 提案请求：一份能力闭包请求（全 catalog 操作面 + 已持有 schema）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiProposalsRequest {
    /// 能力闭包请求；提案空间张成它的整个操作面。
    pub closure: CapabilityClosureRequest,
}

/// 一条带优先级的能力补救提案。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityProposal {
    /// 优先级序号（从 1 连续；越小越先做）。
    pub rank: usize,
    /// 对应的债务工单 id。
    pub ticket_id: String,
    /// 要产出 / 取到的目标 schema。
    pub target_schema: String,
    /// 债务种类（三态之一）。
    pub debt_kind: String,
    /// 消除路径种类。
    pub resolve_kind: String,
    /// 补救动作种类（`atlas.action_registry/1` 登记的动作）。
    pub remedy_action: String,
    /// 该动作在注册表里的处理者。
    pub registry_handler: String,
    /// 权威：永远是 `proposal`（由调用方执行）。
    pub authority: String,
    /// 需要取 / 建的输入 schema。
    pub missing_inputs: Vec<String>,
    /// 消除后变得可算的量。
    pub reachable_after: String,
    /// 解锁的下游 schema 数（排序杠杆）。
    pub unlocks: usize,
    /// 人话理由：由工单与优先级派生。
    pub rationale: String,
}

/// 一份可复算的排序提案报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiProposals {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiProposalsRequest,
    /// 债务台账（提案的来源）。
    pub ledger: DebtLedger,
    /// 排序后的提案（与工单一一对应）。
    pub proposals: Vec<CapabilityProposal>,
    /// 按补救动作种类计数。
    pub counts_by_remedy: BTreeMap<String, usize>,
    /// 提案摘要。
    pub proposals_digest: String,
}

/// 债务优先级：工程债 0（内部建生产者）< 参照/界债 1（内部补参照/算边界）< 事实债 2（外部测量）。
fn priority(debt_kind: &str) -> u8 {
    match debt_kind {
        DEBT_NEEDS_BACKEND => 0,
        DEBT_UNDETERMINED => 1,
        DEBT_MISSING => 2,
        _ => 3,
    }
}

fn priority_label(debt_kind: &str) -> &'static str {
    match debt_kind {
        DEBT_NEEDS_BACKEND => "工程债：补生产者边即在内部扩大能力面",
        DEBT_UNDETERMINED => "参照/界债：补参照或算出精确数学边界",
        DEBT_MISSING => "事实债：需真实模型前向取数（外部测量半环）",
        _ => "未知债务种类",
    }
}

/// 从闭包请求重算债务台账并排成有序提案。
pub fn run_proposals(request: &RsiProposalsRequest) -> RsiProposals {
    let ledger = inventory_debts(&request.closure);
    let registry = builtin_registry();
    let handler_of = |action: &str| -> String {
        registry
            .entries
            .iter()
            .find(|entry| entry.category == CATEGORY_ACTION && entry.kind == action)
            .map(|entry| entry.handler.clone())
            .unwrap_or_default()
    };

    let mut proposals: Vec<CapabilityProposal> = ledger
        .tickets
        .iter()
        .map(|ticket| {
            let target_schema = ticket
                .id
                .split_once(':')
                .map(|(_, schema)| schema.to_string())
                .unwrap_or_else(|| ticket.id.clone());
            let unlocks = ticket
                .resolution
                .reachable_after
                .split(',')
                .filter(|item| !item.trim().is_empty())
                .count();
            let rationale = format!(
                "{}；目标 `{target_schema}`，解锁 {unlocks} 个下游量；动作 `{}`",
                priority_label(&ticket.kind),
                ticket.resolution.remedy_action,
            );
            CapabilityProposal {
                rank: 0,
                ticket_id: ticket.id.clone(),
                target_schema,
                debt_kind: ticket.kind.clone(),
                resolve_kind: ticket.resolution.kind.clone(),
                remedy_action: ticket.resolution.remedy_action.clone(),
                registry_handler: handler_of(&ticket.resolution.remedy_action),
                authority: PROPOSAL_AUTHORITY.into(),
                missing_inputs: ticket.resolution.missing_inputs.clone(),
                reachable_after: ticket.resolution.reachable_after.clone(),
                unlocks,
                rationale,
            }
        })
        .collect();

    // 排序：优先级升序 → 解锁数降序 → 目标 schema 升序 → 工单 id 升序（确定性）。
    proposals.sort_by(|left, right| {
        priority(&left.debt_kind)
            .cmp(&priority(&right.debt_kind))
            .then_with(|| right.unlocks.cmp(&left.unlocks))
            .then_with(|| left.target_schema.cmp(&right.target_schema))
            .then_with(|| left.ticket_id.cmp(&right.ticket_id))
    });
    for (index, proposal) in proposals.iter_mut().enumerate() {
        proposal.rank = index + 1;
    }

    let mut counts_by_remedy: BTreeMap<String, usize> = BTreeMap::new();
    for proposal in &proposals {
        *counts_by_remedy.entry(proposal.remedy_action.clone()).or_default() += 1;
    }

    let mut report = RsiProposals {
        schema: SCHEMA_RSI_PROPOSALS.into(),
        request: request.clone(),
        ledger,
        proposals,
        counts_by_remedy,
        proposals_digest: String::new(),
    };
    report.proposals_digest = sha256_text(&canonical(&report));
    report
}

/// 债务提案 → 内核改进提案（`DESIGN_RSI_CORE` P2「closure/basis 做提案来源」的接线边）。
///
/// [`CapabilityProposal`] 说「缺什么、怎么补」；[`ImprovementProposal`] 说「对仪器做什么
/// 改动、证据检查要收集什么证据」。这里只做**声明层转换**，不发明证据、不执行补救：
/// 转换产物仍是 `authority = proposal`，进 `improve_kernel` 的 STAGE_PROPOSAL 由既有
/// 四元组门控裁定；销账证据由 `resolve_ticket` 生产，闭环重算由 `capability_closure` 做。
pub fn debt_proposal_to_improvement(
    proposal: &CapabilityProposal,
) -> Result<ImprovementProposal, String> {
    if proposal.authority != PROPOSAL_AUTHORITY {
        return Err(format!(
            "债务提案 authority 必须是 `{PROPOSAL_AUTHORITY}`，得到 `{}`",
            proposal.authority
        ));
    }
    let equivalence_risk = match proposal.resolve_kind.as_str() {
        RESOLVE_BUILD_PRODUCER => "新增生产者边；不得改变既有产物的口径、单位或消费方语义",
        RESOLVE_MEASURE => "新增真实测量；不得以合成读数冒充，缺失仍如实 missing",
        RESOLVE_REFERENCE => "新增参照 / 界；参照必须可复算，不是硬编码阈值",
        RESOLVE_BOUNDARY => "新增数学边界声明；不可识别必须给出精确界或不存在性",
        other => return Err(format!("未知消除路径 `{other}`")),
    };
    let improvement = ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: format!("debt.{}", proposal.ticket_id),
        target: proposal.target_schema.clone(),
        target_kind: TARGET_KERNEL.into(),
        claimed_effect: format!(
            "消除债务工单 {}（{}）：{} 目标 {}，由 {} 执行",
            proposal.ticket_id, proposal.debt_kind, proposal.resolve_kind,
            proposal.target_schema, proposal.registry_handler
        ),
        equivalence_risk: equivalence_risk.into(),
        evidence_requirements: vec![
            format!(
                "debt_ledger 销账：resolve_ticket 提交的证据使 {} 出账",
                proposal.ticket_id
            ),
            format!(
                "capability closure 重算：目标 {} 进入 reachable",
                proposal.target_schema
            ),
        ],
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: format!(
            "rsi.proposals rank {} ticket {}（债务台账推导，非手填）",
            proposal.rank, proposal.ticket_id
        ),
    };
    let violations = improvement_proposal_violations(&improvement);
    if !violations.is_empty() {
        return Err(format!("转换产物未过提案闸：{}", violations.join("；")));
    }
    Ok(improvement)
}

/// 把整份排序提案转成内核改进提案序列；顺序即优先级（rank 升序）。
pub fn debt_proposals_to_improvements(
    report: &RsiProposals,
) -> Result<Vec<ImprovementProposal>, String> {
    report
        .proposals
        .iter()
        .map(debt_proposal_to_improvement)
        .collect()
}

/// 复算提案并逐字段比对；返回所有违规项。
pub fn proposals_violations(report: &RsiProposals) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_RSI_PROPOSALS {
        violations.push(format!("契约 id 不是 {SCHEMA_RSI_PROPOSALS}：{}", report.schema));
    }
    if report.request.closure.schema != SCHEMA_CLOSURE_REQUEST {
        violations.push(format!(
            "closure.schema 必须是 {SCHEMA_CLOSURE_REQUEST}，得到 {}",
            report.request.closure.schema
        ));
    }
    let registered = builtin_action_kinds();
    let registry = builtin_registry();
    for proposal in &report.proposals {
        if proposal.authority != PROPOSAL_AUTHORITY {
            violations.push(format!(
                "提案 {} 权威必须是 {PROPOSAL_AUTHORITY}（动作半环断开），得到 {}",
                proposal.ticket_id, proposal.authority
            ));
        }
        if !registered.contains(&proposal.remedy_action.as_str()) {
            violations.push(format!(
                "提案 {} 的动作 `{}` 未在 action_registry 登记",
                proposal.ticket_id, proposal.remedy_action
            ));
        }
        let expected_handler = registry
            .entries
            .iter()
            .find(|entry| entry.category == CATEGORY_ACTION && entry.kind == proposal.remedy_action)
            .map(|entry| entry.handler.clone())
            .unwrap_or_default();
        if proposal.registry_handler != expected_handler {
            violations.push(format!(
                "提案 {} 的 registry_handler `{}` 与注册表 `{expected_handler}` 不一致",
                proposal.ticket_id, proposal.registry_handler
            ));
        }
    }
    for (index, proposal) in report.proposals.iter().enumerate() {
        if proposal.rank != index + 1 {
            violations.push(format!(
                "提案 {} 的 rank {} 必须是连续序号 {}",
                proposal.ticket_id,
                proposal.rank,
                index + 1
            ));
        }
    }
    if report.proposals.len() != report.ledger.tickets.len() {
        violations.push(format!(
            "提案数 {} 与工单数 {} 不一致（必须一一对应）",
            report.proposals.len(),
            report.ledger.tickets.len()
        ));
    }
    let recomputed = run_proposals(&report.request);
    if report.ledger != recomputed.ledger {
        violations.push("债务台账与复算结果不一致".into());
    }
    if report.proposals != recomputed.proposals {
        violations.push("排序提案与复算结果不一致".into());
    }
    if report.counts_by_remedy != recomputed.counts_by_remedy {
        violations.push("按动作计数与复算结果不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.proposals_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("提案摘要与内容不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;