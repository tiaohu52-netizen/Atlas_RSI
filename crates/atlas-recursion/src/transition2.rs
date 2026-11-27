//! `atlas.state_transition/2`：跨层状态绑定（递归真正成为递归的那条边，/2 版）。
//!
//! `transition.rs` 的 /1 只处理 R0 的六种动作；`request2.rs` 的 `next_round_2` 会排出
//! 跨层动作（attack_proposition / crystallize_law / register_reference / revise_law /
//! propose_proposition / refresh_measurement_basis / revalidate_instrument / improve_kernel），
//! 但**没有任何回执 → 状态的转移规则**——多轮 /2 状态此前只能靠外部脚本手拼。
//! 本模块补上：`S_{k+1}` 必须等于 [`apply_transition_2`] 的纯函数重算结果，动作必须
//! 等于核从 `S_k` 重算的动作，回执必须携带**类型化产物**且逐条过 owning crate 的
//! 违例核自证。
//!
//! 项目约束：
//! - 回执是外部生产者执行动作后的**实测结果**（不是假设）：只有 `done` 回执改变状态，
//!   `failed` / `skipped` 不改变状态但必须带原因、不带产物。
//! - `attack_proposition` 的 `undetermined` 攻击不是判定：命题保持未判（诚实缺口会
//!   在下一轮如实重现），只有 survived / refuted 才改变命题状态。
//! - `register_reference` / `order_laws` / `revalidate_instrument` / `improve_kernel`
//!   是**状态中性**动作：接纳记录、Pareto 读数、失效级联、改进计划都是证据与提案，
//!   不是状态变更（authority 恒 proposal，裁定与执行属外部）。
//! - R0 六动作的语义复用 /1 的 [`crate::apply_transition`]（单一实现，不重写第二份）。

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::{
    measurement_basis_from, CapabilityClosure, MeasurementBasis, MeasurementBasisRequest,
};
use atlas_proposition::{
    counterexample_violations, law_quality_order_violations, law_revision_violations,
    law_violations, proposition_violations, reference_acceptance_violations, Counterexample, Law,
    LawQualityOrder, LawRevision, Proposition, ReferenceAcceptance, AUTHORITY_PROPOSAL,
    AUTHORITY_USER_RATIFIED, STATUS_REFUTED, STATUS_SUPPORTED, VERDICT_REFUTED, VERDICT_SURVIVED,
    VERDICT_UNDETERMINED,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Map;

use crate::contract::{canonical, check_object_state, sha256_text, RecursionAction};
use crate::improve::{kernel_improvement_plan_violations, KernelImprovementPlan};
use crate::instrument::{instrument_invalidation_violations, InstrumentInvalidation};
use crate::request2::{
    capability_claim_violations, next_round_2, r0_projection, RecursionRequest2,
    SCHEMA_RECURSION_REQUEST_2,
};
use crate::transition::{is_digest, ActionReceipt, RECEIPT_DONE, RECEIPT_STATUSES};
use crate::{CANDIDATE_STATUS, POPULATION_STATUSES};

/// schema id（/2 跨层状态转移）。
pub const SCHEMA_STATE_TRANSITION_2: &str = "atlas.state_transition/2";

/// /1 `apply_transition` 直接消费的 R0 动作判定（单一来源 = [`crate::ACTION_KINDS`]，
/// 唯一例外 `refresh_measurement_basis` 在 /2 层处理——回执里带的是测量基请求，
/// /1 的 `ActionReceipt` 装不下它的语义）。不再抄第二份名单。
fn r0_action_kind(kind: &str) -> bool {
    crate::ACTION_KINDS.contains(&kind) && kind != crate::ACTION_REFRESH_MEASUREMENT_BASIS
}

/// `/2` 回执携带的类型化产物：动作种类的实测结果，逐条过 owning crate 的违例核。
///
/// `payload_kind` 是判别标签；回执的 `kind` 必须与变体匹配（错配即违例），使
/// 「kind 字符串」与「产物类型」不可能静默漂移。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "payload_kind", rename_all = "snake_case")]
pub enum ActionPayload {
    /// cast_spec / measure_spec / extend_producer 的实测规格。
    Spec {
        /// 结果规格。
        spec: crate::SpecState,
    },
    /// restore_target 的实测证据状态。
    Target {
        /// 结果目标量。
        target: crate::TargetState,
    },
    /// extend_capability / refresh_closure 的重算闭包。
    Closure {
        /// 重算的能力闭包。
        closure: CapabilityClosure,
    },
    /// attack_proposition 的反例记录（复用 `atlas.counterexample/1`）。
    Counterexample {
        /// 攻击产物。
        counterexample: Counterexample,
    },
    /// propose_proposition / propose_law 的新命题。
    Proposition {
        /// 新命题。
        proposition: Proposition,
    },
    /// crystallize_law 的规律（新规律提案，或补充迁移测量或批准后的同 ID 更新）。
    Law {
        /// 规律产物。
        law: Law,
    },
    /// revise_law 的撤回提案（done ⇒ 用户已裁定撤回）。
    Revision {
        /// 修正提案。
        revision: LawRevision,
    },
    /// register_reference 的参照接纳记录（状态中性，留证 + 去重）。
    Acceptance {
        /// 接纳记录（必须 accepted=true）。
        acceptance: ReferenceAcceptance,
    },
    /// order_laws 的多轴 Pareto 读数（状态中性）。
    Order {
        /// 规律质量偏序。
        order: LawQualityOrder,
    },
    /// refresh_measurement_basis 的重算测量基（内嵌请求使核可复算）。
    Basis {
        /// 产生这份基的请求（会成为下一轮的 measurement_basis_request）。
        request: MeasurementBasisRequest,
        /// 按该请求复算的测量基。
        basis: MeasurementBasis,
    },
    /// revalidate_instrument 的失效级联报告（状态中性）。
    Invalidation {
        /// 失效 / 保留工件集。
        invalidation: InstrumentInvalidation,
    },
    /// improve_kernel 的八阶段回路计划（状态中性，authority 恒 proposal）。
    ImprovementPlan {
        /// 内核改进回路计划。
        plan: KernelImprovementPlan,
    },
}

/// `/2` 的一条动作回执：外部生产者执行动作后的实测结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActionReceipt2 {
    /// 动作种类（与所回执的动作相同；回执 kinds ⊆ 核重算动作 kinds，双射保证）。
    pub kind: String,
    /// 动作主体（与所回执的动作相同）。
    pub subject: String,
    /// 执行状态（`done` / `failed` / `skipped`）。
    pub status: String,
    /// session 产物指针（provenance；done 必填）。
    #[serde(default)]
    pub result_ref: String,
    /// 类型化产物（done 必填且必须与 kind 匹配；failed / skipped 必须缺席）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<ActionPayload>,
    /// failed / skipped 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `atlas.state_transition/2` 根对象：一轮跨层绑定的完整证据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateTransition2 {
    /// 格式版本。
    pub schema: String,
    /// 递归链 id（与 prior / next 相同）。
    pub id: String,
    /// 本轮轮次（= prior.round + 1 = next.round）。
    pub round: u64,
    /// 上一轮状态 S_k。
    pub prior: RecursionRequest2,
    /// 上一轮动作 A_k（必须等于内嵌报告（或核从 prior 重算）的动作）。
    pub actions: Vec<RecursionAction>,
    /// 动作回执 R_k（与动作一一对应）。
    pub receipts: Vec<ActionReceipt2>,
    /// 下一轮状态 S_{k+1}（声明值，必须等于 apply 重算）。
    pub next: RecursionRequest2,
    /// 上一轮报告摘要（绑定 prior，next.prior_report 必须等于它）。
    pub prior_report_digest: String,
    /// 本轮（第 k 轮）报告：生成动作 A_k 的那份 report/2。
    ///
    /// 生成环动作（propose_proposition / revalidate_instrument / improve_kernel）
    /// 依赖**上一轮**状态，只有内嵌报告才能核验；不带报告时核只做结构性重算，
    /// 且这三类动作必须缺席。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<crate::RecursionReport2>,
}

/// R0 面的 /1 状态投影（携带 closure，使 extend_capability / refresh_closure
/// 的回执能经 /1 单一实现生效）。
fn transition_r0_projection(request: &RecursionRequest2) -> crate::RecursionRequest {
    crate::RecursionRequest {
        schema: crate::SCHEMA_RECURSION_REQUEST.into(),
        id: request.id.clone(),
        round: request.round,
        prior_report: request.prior_report.clone(),
        axes: request.axes.clone(),
        targets: request.targets.clone(),
        population: request.population.clone(),
        candidates: request.candidates.clone(),
        closure: request.closure.clone(),
        scope: request.scope.clone(),
        budget: request.budget.clone(),
        meta: Map::new(),
    }
}

fn r0_receipt_of(receipt: &ActionReceipt2) -> Option<ActionReceipt> {
    if !r0_action_kind(&receipt.kind) {
        return None;
    }
    let (spec, target, closure) = match &receipt.payload {
        Some(ActionPayload::Spec { spec }) => (Some(spec.clone()), None, None),
        Some(ActionPayload::Target { target }) => (None, Some(target.clone()), None),
        Some(ActionPayload::Closure { closure }) => (None, None, Some(closure.clone())),
        _ => (None, None, None),
    };
    Some(ActionReceipt {
        kind: receipt.kind.clone(),
        subject: receipt.subject.clone(),
        status: receipt.status.clone(),
        result_ref: receipt.result_ref.clone(),
        spec,
        target,
        closure,
        reason: receipt.reason.clone(),
    })
}

/// 回执的 `kind` 与产物变体必须匹配（错配即违例，不允许 kind 说一套 payload 是另一套）。
fn payload_matches_kind(kind: &str, payload: &ActionPayload) -> bool {
    matches!(
        (kind, payload),
        (
            "cast_spec" | "measure_spec" | "extend_producer",
            ActionPayload::Spec { .. }
        ) | ("restore_target", ActionPayload::Target { .. })
            | (
                "extend_capability" | "refresh_closure",
                ActionPayload::Closure { .. }
            )
            | ("attack_proposition", ActionPayload::Counterexample { .. })
            | (
                "propose_proposition" | "propose_law",
                ActionPayload::Proposition { .. }
            )
            | ("crystallize_law", ActionPayload::Law { .. })
            | ("revise_law", ActionPayload::Revision { .. })
            | ("register_reference", ActionPayload::Acceptance { .. })
            | ("order_laws", ActionPayload::Order { .. })
            | ("refresh_measurement_basis", ActionPayload::Basis { .. })
            | ("revalidate_instrument", ActionPayload::Invalidation { .. })
            | ("improve_kernel", ActionPayload::ImprovementPlan { .. })
    )
}

/// 跨层状态转移纯函数：`apply(S_k, A_k, R_k) = S_{k+1}`（/2）。
///
/// R0 六动作经 /1 [`crate::apply_transition`] 单一实现生效；/2 动作按 done 回执
/// 在**回执顺序**上生效（last-done-wins）。`refresh_measurement_basis` 更新下一轮的
/// `measurement_basis_request`（核每轮按请求复算基，基更新 = 请求更新）。
pub fn apply_transition_2(
    prior: &RecursionRequest2,
    actions: &[RecursionAction],
    receipts: &[ActionReceipt2],
    prior_report_digest: &str,
) -> RecursionRequest2 {
    let r0_actions: Vec<RecursionAction> = actions
        .iter()
        .filter(|action| r0_action_kind(&action.kind.as_str()))
        .cloned()
        .collect();
    let r0_receipts: Vec<ActionReceipt> = receipts.iter().filter_map(r0_receipt_of).collect();
    let r0_next = crate::apply_transition(
        &transition_r0_projection(prior),
        &r0_actions,
        &r0_receipts,
        prior_report_digest,
    );

    let mut next = prior.clone();
    next.axes = r0_next.axes;
    next.targets = r0_next.targets;
    next.population = r0_next.population;
    next.candidates = r0_next.candidates;
    next.closure = r0_next.closure;
    next.round = r0_next.round;
    next.id = r0_next.id;
    next.prior_report = r0_next.prior_report;

    // —— /2 层动作的状态效果（按回执顺序；failed/skipped 与状态中性动作不改变状态）——
    for receipt in receipts
        .iter()
        .filter(|receipt| receipt.status == RECEIPT_DONE)
    {
        let Some(payload) = &receipt.payload else {
            continue;
        };
        match (receipt.kind.as_str(), payload) {
            ("attack_proposition", ActionPayload::Counterexample { counterexample }) => {
                if let Some(proposition) = next
                    .propositions
                    .iter_mut()
                    .find(|p| p.id == counterexample.proposition)
                {
                    match counterexample.verdict.as_str() {
                        VERDICT_REFUTED => proposition.status = STATUS_REFUTED.into(),
                        VERDICT_SURVIVED => proposition.status = STATUS_SUPPORTED.into(),
                        // undetermined 攻击不是判定：命题保持未判（诚实缺口如实重现）。
                        VERDICT_UNDETERMINED => {}
                        _ => {}
                    }
                }
            }
            ("propose_proposition" | "propose_law", ActionPayload::Proposition { proposition }) => {
                if !next.propositions.iter().any(|p| p.id == proposition.id) {
                    next.propositions.push(proposition.clone());
                }
            }
            ("crystallize_law", ActionPayload::Law { law }) => {
                match next.laws.iter_mut().find(|existing| existing.id == law.id) {
                    // 同 id 规律：补迁移 / 取得批准后的更新（同 id 同公式）。
                    Some(existing) => *existing = law.clone(),
                    None => next.laws.push(law.clone()),
                }
            }
            ("revise_law", ActionPayload::Revision { revision }) => {
                next.laws
                    .retain(|law| !revision.retracted.contains(&law.id));
            }
            ("refresh_measurement_basis", ActionPayload::Basis { request, .. }) => {
                next.measurement_basis_request = Some(request.clone());
            }
            // register_reference / order_laws / revalidate_instrument / improve_kernel：
            // 证据与提案，不是状态变更（authority 恒 proposal，裁定与执行属外部）。
            _ => {}
        }
    }
    next
}

/// 转移摘要：绑定 prior 摘要、动作序列与回执序列（供链规则引用）。
pub fn transition_digest_2(transition: &StateTransition2) -> String {
    sha256_text(&format!(
        "{}|{}|{}",
        canonical(&transition.prior),
        canonical(&transition.actions),
        canonical(&transition.receipts)
    ))
}

fn subject_id<'a>(subject: &'a str, prefix: &str) -> Option<&'a str> {
    subject.strip_prefix(prefix)
}

/// 单条 done 回执的类型化产物自证（复用 owning crate 的违例核，单一实现）。
fn payload_violations(
    prior: &RecursionRequest2,
    receipt: &ActionReceipt2,
    payload: &ActionPayload,
) -> Vec<String> {
    let label = format!("receipt[{}:{}]", receipt.kind, receipt.subject);
    let mut out = Vec::new();
    match payload {
        ActionPayload::Spec { spec } => {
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
        ActionPayload::Target { target } => {
            if subject_id(&receipt.subject, "target:") != Some(target.quantity.as_str()) {
                out.push(format!(
                    "{label}: target.quantity `{}` 与主体不一致",
                    target.quantity
                ));
            }
        }
        ActionPayload::Closure { closure } => {
            out.extend(
                atlas_capability::capability_closure_violations(closure)
                    .into_iter()
                    .map(|message| format!("{label}.closure: {message}")),
            );
        }
        ActionPayload::Counterexample { counterexample } => {
            out.extend(
                counterexample_violations(counterexample)
                    .into_iter()
                    .map(|message| format!("{label}.counterexample: {message}")),
            );
            if subject_id(&receipt.subject, "proposition:")
                .is_some_and(|id| id != counterexample.proposition.as_str())
            {
                out.push(format!(
                    "{label}: 反例攻击的是 `{}`，与主体不一致",
                    counterexample.proposition
                ));
            }
            if !prior
                .propositions
                .iter()
                .any(|p| p.id == counterexample.proposition)
            {
                out.push(format!(
                    "{label}: 被攻击命题 `{}` 不在 prior 命题池里",
                    counterexample.proposition
                ));
            }
        }
        ActionPayload::Proposition { proposition } => {
            out.extend(
                proposition_violations(proposition)
                    .into_iter()
                    .map(|message| format!("{label}.proposition: {message}")),
            );
            if prior.propositions.iter().any(|p| p.id == proposition.id) {
                out.push(format!(
                    "{label}: 命题 `{}` 已在 prior 命题池里（propose 不重复提出）",
                    proposition.id
                ));
            }
        }
        ActionPayload::Law { law } => {
            out.extend(
                law_violations(law)
                    .into_iter()
                    .map(|message| format!("{label}.law: {message}")),
            );
            if law.authority != AUTHORITY_PROPOSAL && law.authority != AUTHORITY_USER_RATIFIED {
                out.push(format!(
                    "{label}: 规律权威 `{}` 不在 proposal / user_ratified",
                    law.authority
                ));
            }
            if let Some(existing) = prior.laws.iter().find(|item| item.id == law.id) {
                // 同 id 更新必须同公式（同名不证明同一；不同公式是另一条规律）。
                if existing.formula != law.formula {
                    out.push(format!(
                        "{label}: 规律 `{}` 的公式与台账不一致（同 ID 不同公式不得替换）",
                        law.id
                    ));
                }
            }
        }
        ActionPayload::Revision { revision } => {
            out.extend(
                law_revision_violations(revision)
                    .into_iter()
                    .map(|message| format!("{label}.revision: {message}")),
            );
            if revision.authority != AUTHORITY_PROPOSAL {
                out.push(format!(
                    "{label}: 修正权威必须是 `{AUTHORITY_PROPOSAL}`（撤回由用户裁定）"
                ));
            }
            // 修正提案必须针对**本轮台账**计算：嵌入的承诺集与 prior 台账逐字节一致。
            if canonical(&revision.laws) != canonical(&prior.laws) {
                out.push(format!(
                    "{label}: 修正提案嵌入的规律台账与 prior 台账不一致（提案必须对本轮状态计算）"
                ));
            }
        }
        ActionPayload::Acceptance { acceptance } => {
            out.extend(
                reference_acceptance_violations(acceptance)
                    .into_iter()
                    .map(|message| format!("{label}.acceptance: {message}")),
            );
            if !acceptance.accepted {
                out.push(format!(
                    "{label}: 未接纳的参照不能作为 done 回执（不接纳是 failed/skipped 的事实）"
                ));
            }
            if subject_id(&receipt.subject, "proposition:")
                .is_some_and(|id| id != acceptance.proposition.as_str())
            {
                out.push(format!(
                    "{label}: 接纳的命题 `{}` 与主体不一致",
                    acceptance.proposition
                ));
            }
            if !prior.laws.iter().any(|law| law.id == acceptance.law) {
                out.push(format!(
                    "{label}: 接纳来源规律 `{}` 不在 prior 台账里",
                    acceptance.law
                ));
            }
        }
        ActionPayload::Order { order } => {
            out.extend(
                law_quality_order_violations(order)
                    .into_iter()
                    .map(|message| format!("{label}.order: {message}")),
            );
        }
        ActionPayload::Basis { request, basis } => {
            let recomputed = measurement_basis_from(request);
            if canonical(&recomputed) != canonical(basis) {
                out.push(format!(
                    "{label}: measurement_basis 与内嵌 request 复算结果不一致"
                ));
            }
            if request.targets.iter().collect::<BTreeSet<_>>()
                != prior.measurement_targets.iter().collect::<BTreeSet<_>>()
            {
                out.push(format!(
                    "{label}: 测量基 request.targets 必须与本轮 measurement_targets 完全相等"
                ));
            }
        }
        ActionPayload::Invalidation { invalidation } => {
            out.extend(
                instrument_invalidation_violations(invalidation)
                    .into_iter()
                    .map(|message| format!("{label}.invalidation: {message}")),
            );
        }
        ActionPayload::ImprovementPlan { plan } => {
            out.extend(
                kernel_improvement_plan_violations(plan)
                    .into_iter()
                    .map(|message| format!("{label}.plan: {message}")),
            );
        }
    }
    out
}

/// 跨层绑定判定核（规则 `recursion.transition_sound_2`）。
pub fn transition_violations_2(transition: &StateTransition2) -> Vec<String> {
    let mut out = Vec::new();
    if transition.schema != SCHEMA_STATE_TRANSITION_2 {
        out.push(format!(
            "schema 必须是 `{SCHEMA_STATE_TRANSITION_2}`，得到 `{}`",
            transition.schema
        ));
    }
    if transition.id.trim().is_empty() {
        out.push("id 不能为空".into());
    }
    if transition.prior.schema != SCHEMA_RECURSION_REQUEST_2 {
        out.push(format!(
            "prior.schema 必须是 `{SCHEMA_RECURSION_REQUEST_2}`"
        ));
    }
    if transition.next.schema != SCHEMA_RECURSION_REQUEST_2 {
        out.push(format!("next.schema 必须是 `{SCHEMA_RECURSION_REQUEST_2}`"));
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

    // 动作必须由核重算，不能手注入：内嵌报告时与报告动作逐字节比对（报告自身的
    // 复算已涵盖生成环的 prior-of-prior）；不带报告时只做结构性重算，且依赖
    // 上一轮状态的生成环动作必须缺席（没有证据就不许出现）。
    match &transition.report {
        Some(report) => {
            out.extend(
                crate::request2::recursion_violations_2(report)
                    .into_iter()
                    .map(|message| format!("report: {message}")),
            );
            if canonical(&report.request) != canonical(&transition.prior) {
                out.push("内嵌 report.request 必须等于 prior（S_k）".into());
            }
            if canonical(&report.actions) != canonical(&transition.actions) {
                out.push("动作序列必须等于内嵌报告的动作（核重算），不能手注入或篡改".into());
            }
            if report.report_digest != transition.prior_report_digest {
                out.push("prior_report_digest 必须等于内嵌报告的 report_digest".into());
            }
        }
        None => {
            let kernel_actions = next_round_2(None, &transition.prior).actions;
            if canonical(&kernel_actions) != canonical(&transition.actions) {
                out.push(
                    "动作序列必须等于 next_round_2(prior).actions（核重算），不能手注入或篡改"
                        .into(),
                );
            }
            for kind in [
                "propose_proposition",
                "revalidate_instrument",
                "improve_kernel",
            ] {
                if transition.actions.iter().any(|action| action.kind == kind) {
                    out.push(format!(
                        "动作 `{kind}` 依赖上一轮状态（生成环 / 仪器自变化 / 复发触发），必须内嵌该轮 report/2 才能核验"
                    ));
                }
            }
        }
    }

    // prior / next 的状态自洽（对象面 + 能力主张绑定）。
    for (label, state) in [("prior", &transition.prior), ("next", &transition.next)] {
        let mut object_violations = Vec::new();
        check_object_state(
            &r0_projection(state, state.budget.max_actions),
            &mut object_violations,
        );
        out.extend(
            object_violations
                .into_iter()
                .map(|message| format!("{label}: {message}")),
        );
        out.extend(
            capability_claim_violations(state)
                .into_iter()
                .map(|message| format!("{label}: {message}")),
        );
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

    // 回执结构：状态白名单、原因、产物与主体一致且逐条自证。
    for receipt in &transition.receipts {
        let label = format!("receipt[{}:{}]", receipt.kind, receipt.subject);
        // 种类合法性不用再查第二份名单：回执与核重算动作的双射（上面）已经
        // 拒绝任何核没排出的种类——开放词表经 action_registry 扩展也天然放行。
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
            if receipt.payload.is_some() {
                out.push(format!(
                    "{label}: status={} 不得携带产物（未执行就没有结果）",
                    receipt.status
                ));
            }
            continue;
        }
        if receipt.result_ref.trim().is_empty() {
            out.push(format!(
                "{label}: status=done 必须带 result_ref（provenance）"
            ));
        }
        match &receipt.payload {
            None => out.push(format!("{label}: done 回执必须携带类型化产物")),
            Some(payload) => {
                if !payload_matches_kind(&receipt.kind, payload) {
                    out.push(format!(
                        "{label}: 产物类型与动作种类 `{}` 不匹配",
                        receipt.kind
                    ));
                }
                out.extend(payload_violations(&transition.prior, receipt, payload));
            }
        }
    }

    // 跨轮绑定核心：next 必须等于 apply 重算。
    let recomputed = apply_transition_2(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
    if canonical(&recomputed) != canonical(&transition.next) {
        out.push(
            "next 状态必须等于 apply_transition_2(prior, actions, receipts) 的重算结果（跨层状态绑定，不能夹带篡改）"
                .into(),
        );
    }
    out
}

/// 命题未判状态（诚实缺失报告的判定基准）。
pub const PROPOSITION_UNDECIDED: &str = "proposed";

#[cfg(test)]
mod tests;
