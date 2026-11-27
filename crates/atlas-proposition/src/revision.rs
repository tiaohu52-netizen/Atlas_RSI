//! 根据反例提出一组保持一致的规律修订。
//!
//! `proposition.attack` 产出反例；当反例**证伪**（`refuted`）一条命题时，规律台账里
//! 凡做出同一主张（公式相同）且其适用域**覆盖**被证伪命题域（[`domain_covers`]）的规律，
//! 都在该反例处被推翻。本模块把「counterexample(refuted) + 规律台账」喂给 M 线修订组件
//! [`atlas_revision::evaluate_consistent`]（tier-leximax 最大一致子集），算出
//! **撤回最小承诺集、保一致性**的 [`LawRevision`] 提案。这是 T20「规律 → 参照」环的反向边：
//! 参照接纳扩张可判面，修正消费边在规律被推翻时收回承诺。
//!
//! # 编码与边界
//!
//! 每条规律是一个不透明承诺原子（原子名 = 规律 id，「该规律在其域内成立」），同等可撤回
//! （[`LAW_TIER`]，无内在可靠性层级）。触发修正的反例作为**受保护承诺**（[`EVIDENCE_TIER`]，
//! 高于规律层）：它是观测、不是可撤回承诺。tier-leximax 先保最高层（证据必被保留），再在
//! 规律层最大化保留数 ⇒ 恰好撤回与证据冲突的规律（被牵连集），保留其余。证据公式是被牵连
//! 规律原子的否定合取。公式是自由串、Atlas 不解析其语法，故牵连判据落在**公式相等 + 域覆盖**上：
//! 域不覆盖被证伪命题域的规律不被牵连（**域外不外推**，与参照接纳同一宪法）。台账为空 ⇒ 无承诺
//! 可撤回；台账超出声明枚举预算 ⇒ `needs_backend`，不静默截断。
//!
//! 提案嵌入反例 / 命题 / 台账 / 预算，使规则 [`law_revision_violations`] 能独立复算牵连集与
//! 撤回集，手改结论即违例。修正永远是 `authority = proposal`，撤回由用户裁定，不自动改台账。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use atlas_revision::{
    evaluate_consistent, CommitmentDecl, EvidenceDecl, Formula, RevisionError, RevisionRequest,
    SCHEMA_REVISION_REQUEST,
};

use crate::contract::{
    counterexample_violations, law_violations, proposition_violations, provenance_violations,
    Counterexample, Law, Proposition, Provenance, AUTHORITY_PROPOSAL, VERDICT_REFUTED,
};
use crate::domain::domain_covers;
use crate::ops::PropositionError;

/// 修正请求的枚举预算类型（[`ProposeRevisionRequest::budget`]），再导出供调用方构造请求。
pub use atlas_revision::BudgetDecl;

/// schema id。
pub const SCHEMA_LAW_REVISION: &str = "atlas.law_revision/1";

/// 修正提案请求 schema id（装配端口契约；请求体即 [`ProposeRevisionRequest`]）。
pub const SCHEMA_PROPOSE_REVISION_REQUEST: &str = "atlas.propose_revision_request/1";

/// 修正判据：tier-leximax（先保最高层承诺，再在同层内最大化保留数）。
pub const CRITERION_TIER_LEXIMAX: &str = "tier_leximax";

/// 规律承诺层：所有规律同等可撤回（无内在可靠性层级）。
const LAW_TIER: u32 = 0;
/// 证据承诺层：触发修正的反例是观测、不是可撤回承诺，高于规律层而被保护。
const EVIDENCE_TIER: u32 = 1;

/// `atlas.law_revision/1` 根对象：一次规律修正提案（嵌入全部输入供独立复算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawRevision {
    /// 格式版本。
    pub schema: String,
    /// 触发修正的证伪反例（嵌入使 verdict 可复算）。
    pub counterexample: Counterexample,
    /// 被证伪的命题（提供公式与域）。
    pub proposition: Proposition,
    /// 规律台账（承诺集）。
    pub laws: Vec<Law>,
    /// 枚举预算（没有默认值；超限 ⇒ needs_backend）。
    pub budget: BudgetDecl,
    /// 被反例牵连的规律 id（公式相同且域覆盖被证伪命题域；必须等于复算）。
    pub implicated: Vec<String>,
    /// 提案撤回的规律 id（最大一致子集的最小撤回集；必须等于复算）。
    pub retracted: Vec<String>,
    /// 提案保留的规律 id（必须等于复算）。
    pub kept: Vec<String>,
    /// 保留集与证据一致（AGM 一致性公设；必须等于复算）。
    pub consistent: bool,
    /// 修正判据（[`CRITERION_TIER_LEXIMAX`]）。
    pub criterion: String,
    /// 权威：修正永远是提案，撤回由用户裁定。
    pub authority: String,
    /// 出处。
    pub provenance: Provenance,
}

/// 修正提案请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProposeRevisionRequest {
    /// 触发修正的反例（须 `refuted`）。
    pub counterexample: Counterexample,
    /// 被证伪的命题。
    pub proposition: Proposition,
    /// 规律台账。
    pub laws: Vec<Law>,
    /// 枚举预算（调用方声明，无默认）。
    pub budget: BudgetDecl,
    /// 出处。
    pub provenance: Provenance,
}

/// 复算结果：牵连集 + 撤回 / 保留集 + 一致性。生产者与规则共用（单一实现）。
struct RevisionOutcome {
    implicated: Vec<String>,
    retracted: Vec<String>,
    kept: Vec<String>,
    consistent: bool,
}

/// 把修订组件的三态错误映射到命题组件错误（保留 needs_backend 区分）。
fn map_revision_error(error: RevisionError) -> PropositionError {
    match error {
        RevisionError::Missing(m) => PropositionError::Missing(m),
        RevisionError::Undetermined(u) => PropositionError::Undetermined(u),
        RevisionError::NeedsBackend(b) => PropositionError::NeedsBackend(b),
    }
}

/// 反例的稳定身份（与 crystallize 的支撑/反例 id 同口径）。
fn counterexample_id(counterexample: &Counterexample) -> String {
    format!("{}@{}", counterexample.proposition, counterexample.artifact)
}

/// 牵连判据：规律公式与命题相同，且规律域覆盖命题域（域外不外推）。
/// 修正消费边与递归修正环共用此判据（单一实现）。
pub fn law_implicated(law: &Law, proposition: &Proposition) -> bool {
    law.formula == proposition.formula && domain_covers(&law.domain, &proposition.domain)
}

/// 复算牵连集与最大一致子集撤回集。台账为空 ⇒ 无承诺可撤回（不调用枚举核）。
fn compute_revision(
    counterexample: &Counterexample,
    proposition: &Proposition,
    laws: &[Law],
    budget: &BudgetDecl,
) -> Result<RevisionOutcome, PropositionError> {
    let mut implicated: Vec<String> = laws
        .iter()
        .filter(|law| law_implicated(law, proposition))
        .map(|law| law.id.clone())
        .collect();
    implicated.sort();

    if laws.is_empty() {
        return Ok(RevisionOutcome {
            implicated,
            retracted: Vec::new(),
            kept: Vec::new(),
            consistent: true,
        });
    }

    // 每条规律 = 一个可撤回承诺原子（LAW_TIER）；证据 = 受保护承诺（EVIDENCE_TIER），
    // 公式为被牵连规律原子的否定合取（无牵连 ⇒ 永真）。tier-leximax 先保证据、再最大化保留规律。
    let atoms: Vec<String> = laws.iter().map(|law| law.id.clone()).collect();
    let evidence_id = counterexample_id(counterexample);
    let evidence_formula = implicated.iter().fold(Formula::True, |acc, id| {
        Formula::And(Box::new(acc), Box::new(Formula::Not(Box::new(Formula::Atom(id.clone())))))
    });
    let mut commitments: Vec<CommitmentDecl> = laws
        .iter()
        .map(|law| CommitmentDecl {
            id: law.id.clone(),
            formula: Formula::Atom(law.id.clone()),
            tier: Some(LAW_TIER),
            retractable: None,
            premises: Vec::new(),
        })
        .collect();
    commitments.push(CommitmentDecl {
        id: evidence_id.clone(),
        formula: evidence_formula.clone(),
        tier: Some(EVIDENCE_TIER),
        retractable: Some(false),
        premises: Vec::new(),
    });
    let request = RevisionRequest {
        schema: Some(SCHEMA_REVISION_REQUEST.into()),
        id: None,
        atoms,
        commitments,
        evidence: EvidenceDecl { id: evidence_id, formula: evidence_formula, tier: None },
        mode: String::new(),
        budget: budget.clone(),
    };
    let reading = evaluate_consistent(&request, CRITERION_TIER_LEXIMAX).map_err(map_revision_error)?;

    // 输出只取规律承诺：证据承诺恒被保留，不进规律的撤回/保留账。
    let law_ids: BTreeSet<&str> = laws.iter().map(|law| law.id.as_str()).collect();
    let retracted: Vec<String> = reading
        .retracted
        .iter()
        .filter(|id| law_ids.contains(id.as_str()))
        .cloned()
        .collect();
    let kept: Vec<String> = reading
        .kept
        .iter()
        .filter(|id| law_ids.contains(id.as_str()))
        .cloned()
        .collect();
    Ok(RevisionOutcome { implicated, retracted, kept, consistent: reading.status == "ready" })
}

/// 修正提案纯生产者：证伪反例 + 规律台账 → 撤回最小承诺集的可独立复算提案。
pub fn propose_revision(req: ProposeRevisionRequest) -> Result<LawRevision, PropositionError> {
    let mut violations = counterexample_violations(&req.counterexample);
    violations.extend(proposition_violations(&req.proposition));
    for law in &req.laws {
        violations.extend(law_violations(law));
    }
    violations.extend(provenance_violations("provenance", &req.provenance));
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    if req.counterexample.verdict != VERDICT_REFUTED {
        return Err(PropositionError::Undetermined(format!(
            "反例判定为 `{}`，未证伪命题；修正只在 refuted 时触发（survived/undetermined 不撤回承诺）",
            req.counterexample.verdict
        )));
    }
    if req.counterexample.proposition != req.proposition.id {
        return Err(PropositionError::Invalid(format!(
            "反例攻击的是 `{}`，不是被修正的命题 `{}`",
            req.counterexample.proposition, req.proposition.id
        )));
    }
    if req.counterexample.proposition_formula != req.proposition.formula {
        return Err(PropositionError::Invalid(format!(
            "反例携带的公式 `{}` 与被修正命题 `{}` 不一致或缺失；同 ID 不同公式不得触发撤回",
            req.counterexample.proposition_formula, req.proposition.formula
        )));
    }
    let outcome = compute_revision(&req.counterexample, &req.proposition, &req.laws, &req.budget)?;
    let revision = LawRevision {
        schema: SCHEMA_LAW_REVISION.into(),
        counterexample: req.counterexample,
        proposition: req.proposition,
        laws: req.laws,
        budget: req.budget,
        implicated: outcome.implicated,
        retracted: outcome.retracted,
        kept: outcome.kept,
        consistent: outcome.consistent,
        criterion: CRITERION_TIER_LEXIMAX.into(),
        authority: AUTHORITY_PROPOSAL.into(),
        provenance: req.provenance,
    };
    let violations = law_revision_violations(&revision);
    if violations.is_empty() {
        Ok(revision)
    } else {
        Err(PropositionError::Invalid(violations.join("; ")))
    }
}

/// 修正违例核（规则 `proposition.law_revision_sound`）：牵连集与撤回集必须由内嵌输入复算。
pub fn law_revision_violations(r: &LawRevision) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_LAW_REVISION {
        out.push(format!("schema 必须是 `{SCHEMA_LAW_REVISION}`，得到 `{}`", r.schema));
    }
    out.extend(counterexample_violations(&r.counterexample));
    out.extend(proposition_violations(&r.proposition));
    for (i, law) in r.laws.iter().enumerate() {
        for v in law_violations(law) {
            out.push(format!("laws[{i}]: {v}"));
        }
    }
    out.extend(provenance_violations("provenance", &r.provenance));
    if r.budget.max_worlds == 0 || r.budget.max_subsets == 0 {
        out.push("budget 不能为 0（枚举预算没有默认值）".into());
    }
    if r.counterexample.verdict != VERDICT_REFUTED {
        out.push(format!(
            "修正只在反例 refuted 时触发，得到 `{}`（未证伪不撤回承诺）",
            r.counterexample.verdict
        ));
    }
    if r.counterexample.proposition != r.proposition.id {
        out.push(format!(
            "反例命题 `{}` 与被修正命题 `{}` 不一致",
            r.counterexample.proposition, r.proposition.id
        ));
    }
    if r.counterexample.proposition_formula != r.proposition.formula {
        out.push(format!(
            "反例公式 `{}` 与被修正命题公式 `{}` 不一致或缺失；同 ID 不同公式不得触发撤回",
            r.counterexample.proposition_formula, r.proposition.formula
        ));
    }
    if r.criterion != CRITERION_TIER_LEXIMAX {
        out.push(format!(
            "criterion 必须是 `{CRITERION_TIER_LEXIMAX}`（证据受保护、规律同等可撤回），得到 `{}`",
            r.criterion
        ));
    }
    if r.authority != AUTHORITY_PROPOSAL {
        out.push(format!(
            "修正提案 authority 必须是 `{AUTHORITY_PROPOSAL}`（动作半环永远断开，撤回由用户裁定），得到 `{}`",
            r.authority
        ));
    }
    match compute_revision(&r.counterexample, &r.proposition, &r.laws, &r.budget) {
        Err(error) => out.push(format!("无法由内嵌输入复算修正：{}", error.reason())),
        Ok(outcome) => {
            if r.implicated != outcome.implicated {
                out.push(format!(
                    "implicated {:?} 与「公式相同 + 域覆盖」复算 {:?} 不一致（域外不外推）",
                    r.implicated, outcome.implicated
                ));
            }
            if r.retracted != outcome.retracted {
                out.push(format!(
                    "retracted {:?} 与最大一致子集复算 {:?} 不一致（撤回最小承诺集）",
                    r.retracted, outcome.retracted
                ));
            }
            if r.kept != outcome.kept {
                out.push(format!(
                    "kept {:?} 与最大一致子集复算 {:?} 不一致",
                    r.kept, outcome.kept
                ));
            }
            if r.consistent != outcome.consistent {
                out.push(format!(
                    "consistent={} 与复算 {} 不一致（保留集须与证据一致）",
                    r.consistent, outcome.consistent
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
