//! 记录改进提案及对其所需证据的判断。
//!
//! 外部改进提案者（或内核自改进回路）提交 [`ImprovementProposal`]：对象 / 声明效果 /
//! 等价性风险 / 证据需求。基座的**证据检查** [`gate_proposal`] 收集逐条证据
//! （foundry 孪生 / equivalence 差分 / envelope.assess 的判定），产出四元组裁定
//! [`ImprovementVerdict`]：`(value, reference, uncertainty, provenance)`。
//!
//! 报告标为 `authority = proposal`。训练、改权重与注册按用户决定执行。
//! 每项证据记录为 `satisfied`、`refuted` 或 `missing`。
//! 有反驳 ⇒ `rejected`，缺证据 ⇒ `undetermined`（不补 0、不猜），全满足 ⇒ `accepted_for_review`
//! （可供用户裁定，仍不是执行）。裁判误收率界 `uncertainty` 由调用方声明、原样保留。
//!
//! 裁定内嵌需求与三类证据，使规则 [`improvement_verdict_violations`] 能独立复算 `value` 与分区。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// 改进提案 schema id。
pub const SCHEMA_IMPROVEMENT_PROPOSAL: &str = "atlas.improvement_proposal/1";
/// 门控裁定 schema id。
pub const SCHEMA_IMPROVEMENT_VERDICT: &str = "atlas.improvement_verdict/1";
/// 门控请求 schema id（装配端口契约；请求体即 [`GateProposalRequest`]）。
pub const SCHEMA_GATE_PROPOSAL_REQUEST: &str = "atlas.gate_proposal_request/1";

/// 改进对象：内核自身（P7）。
pub const TARGET_KERNEL: &str = "kernel";
/// 改进对象：外部模型 / 工件（P8）。
pub const TARGET_EXTERNAL: &str = "external";
/// 对象种类白名单。
pub const TARGET_KINDS: [&str; 2] = [TARGET_KERNEL, TARGET_EXTERNAL];

/// 裁定：证据全满足，可供用户裁定（仍不是执行）。
pub const VERDICT_ACCEPTED_FOR_REVIEW: &str = "accepted_for_review";
/// 裁定：证据反驳了声明效果。
pub const VERDICT_REJECTED: &str = "rejected";
/// 裁定：缺证据，未判定（不补 0）。
pub const VERDICT_UNDETERMINED: &str = "undetermined";
/// 裁定值白名单。
pub const IMPROVEMENT_VERDICTS: [&str; 3] = [
    VERDICT_ACCEPTED_FOR_REVIEW,
    VERDICT_REJECTED,
    VERDICT_UNDETERMINED,
];

/// 证据状态：满足。
pub const EVIDENCE_SATISFIED: &str = "satisfied";
/// 证据状态：反驳。
pub const EVIDENCE_REFUTED: &str = "refuted";
/// 证据状态：缺失。
pub const EVIDENCE_MISSING: &str = "missing";
/// 证据状态白名单。
pub const EVIDENCE_STATUSES: [&str; 3] = [EVIDENCE_SATISFIED, EVIDENCE_REFUTED, EVIDENCE_MISSING];

/// 外部执行永远断开：裁定永远是提案。
pub const IMPROVEMENT_AUTHORITY: &str = "proposal";

/// `atlas.improvement_proposal/1` 根对象：一份外部 / 内核改进提案。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ImprovementProposal {
    /// 格式版本。
    pub schema: String,
    /// 提案 id。
    pub id: String,
    /// 改进对象（artifact / 内核组件 id）。
    pub target: String,
    /// 对象种类（[`TARGET_KINDS`] 之一）。
    pub target_kind: String,
    /// 声明效果（人话，提案者主张）。
    pub claimed_effect: String,
    /// 等价性风险（可能破坏什么）。
    pub equivalence_risk: String,
    /// 证据需求（证据检查要收集哪些证据；非空）。
    pub evidence_requirements: Vec<String>,
    /// 权威：永远是 `proposal`。
    pub authority: String,
    /// 出处。
    pub provenance: String,
}

/// 一条证据需求的判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateEvidence {
    /// 对应的证据需求（须出现在提案的 evidence_requirements）。
    pub requirement: String,
    /// 证据状态（[`EVIDENCE_STATUSES`] 之一）。
    pub status: String,
    /// 证据指针（session / artifact / 组件调用）。
    pub reference: String,
}

/// `atlas.improvement_verdict/1` 根对象：四元组门控裁定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ImprovementVerdict {
    /// 格式版本。
    pub schema: String,
    /// 被裁定的提案 id。
    pub proposal: String,
    /// 四元组 value：裁定（[`IMPROVEMENT_VERDICTS`] 之一，由证据三态重算）。
    pub value: String,
    /// 四元组 reference：证据指针汇总。
    pub reference: String,
    /// 四元组 uncertainty：裁判误收率界（调用方声明，原样保留；缺 = 未知）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    /// 四元组 provenance：出处。
    pub provenance: String,
    /// 权威：永远是 `proposal`（外部执行留外部）。
    pub authority: String,
    /// 提案的证据需求（嵌入使规则可独立复算分区）。
    pub requirements: Vec<String>,
    /// 满足的需求。
    pub satisfied: Vec<String>,
    /// 被反驳的需求。
    pub refuted: Vec<String>,
    /// 缺失的需求。
    pub missing: Vec<String>,
}

/// 门控请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateProposalRequest {
    /// 待裁定的改进提案。
    pub proposal: ImprovementProposal,
    /// 逐条证据判定。
    pub evidence: Vec<GateEvidence>,
    /// 裁判误收率界（可选；来自 judge_calibration，原样保留）。
    #[serde(default)]
    pub judge_false_accept: Option<f64>,
    /// 出处。
    pub provenance: String,
}

/// 改进提案错误。
#[derive(Debug, Clone, PartialEq)]
pub enum ProposalError {
    /// 输入非法。
    Invalid(String),
}

impl ProposalError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            ProposalError::Invalid(m) => m,
        }
    }
}

/// 改进提案违例核（规则 `recursion.improvement_proposal_sound`）。
pub fn improvement_proposal_violations(p: &ImprovementProposal) -> Vec<String> {
    let mut out = Vec::new();
    if p.schema != SCHEMA_IMPROVEMENT_PROPOSAL {
        out.push(format!(
            "schema 必须是 `{SCHEMA_IMPROVEMENT_PROPOSAL}`，得到 `{}`",
            p.schema
        ));
    }
    for (name, value) in [
        ("id", &p.id),
        ("target", &p.target),
        ("claimed_effect", &p.claimed_effect),
        ("equivalence_risk", &p.equivalence_risk),
        ("provenance", &p.provenance),
    ] {
        if value.trim().is_empty() {
            out.push(format!("{name} 不能为空"));
        }
    }
    if !TARGET_KINDS.contains(&p.target_kind.as_str()) {
        out.push(format!(
            "未知 target_kind `{}`（只允许 kernel / external）",
            p.target_kind
        ));
    }
    if p.authority != IMPROVEMENT_AUTHORITY {
        out.push(format!(
            "改进提案 authority 必须是 `{IMPROVEMENT_AUTHORITY}`（动作半环断开），得到 `{}`",
            p.authority
        ));
    }
    if p.evidence_requirements.is_empty() {
        out.push("evidence_requirements 为空：提案必须声明验证半环要收集哪些证据".into());
    }
    let mut seen = BTreeSet::new();
    for req in &p.evidence_requirements {
        if req.trim().is_empty() {
            out.push("evidence_requirements 含空需求".into());
        } else if !seen.insert(req.as_str()) {
            out.push(format!("证据需求 `{req}` 重复"));
        }
    }
    out
}

/// 由证据三态重算裁定：有反驳 ⇒ rejected，缺证据 ⇒ undetermined，全满足 ⇒ accepted_for_review。
///
/// 判定本身由 Lean 形式化层提取的受信内核执行：atlas-formal-bridge 的
/// verdict_of_flags 由 Conformance/emit_verdict.lean 的 Lean 内核判定表生成
/// （生成器 atlas-formal/scripts/generate_bridge.py），对应定理
/// Atlas.Extract.verdictOfFlags_accepted_iff。本函数只做参数归并，不再持有
/// 第二份手写判据；差分一致性由 cargo test -p atlas-formal-bridge 守住。
pub fn recompute_verdict_value(
    satisfied: &[String],
    refuted: &[String],
    missing: &[String],
) -> &'static str {
    atlas_formal_bridge::verdict::recompute_verdict_value(satisfied, refuted, missing)
}

/// 门控纯生产者：收集逐条证据，产四元组裁定（authority 永远 proposal）。
pub fn gate_proposal(req: GateProposalRequest) -> Result<ImprovementVerdict, ProposalError> {
    let violations = improvement_proposal_violations(&req.proposal);
    if !violations.is_empty() {
        return Err(ProposalError::Invalid(violations.join("; ")));
    }
    if req.provenance.trim().is_empty() {
        return Err(ProposalError::Invalid("provenance 不能为空".into()));
    }
    let requirements = &req.proposal.evidence_requirements;
    let mut satisfied = Vec::new();
    let mut refuted = Vec::new();
    let mut missing = Vec::new();
    let mut references = Vec::new();
    for requirement in requirements {
        let evidence = req.evidence.iter().find(|e| &e.requirement == requirement);
        match evidence {
            Some(e) if e.status == EVIDENCE_SATISFIED => {
                satisfied.push(requirement.clone());
                references.push(e.reference.clone());
            }
            Some(e) if e.status == EVIDENCE_REFUTED => {
                refuted.push(requirement.clone());
                references.push(e.reference.clone());
            }
            Some(e) if e.status == EVIDENCE_MISSING => missing.push(requirement.clone()),
            Some(e) => {
                return Err(ProposalError::Invalid(format!(
                    "证据 `{}` 未知 status `{}`",
                    e.requirement, e.status
                )));
            }
            None => missing.push(requirement.clone()),
        }
    }
    let verdict = ImprovementVerdict {
        schema: SCHEMA_IMPROVEMENT_VERDICT.into(),
        proposal: req.proposal.id,
        value: recompute_verdict_value(&satisfied, &refuted, &missing).into(),
        reference: references.join("; "),
        uncertainty: req.judge_false_accept,
        provenance: req.provenance,
        authority: IMPROVEMENT_AUTHORITY.into(),
        requirements: requirements.clone(),
        satisfied,
        refuted,
        missing,
    };
    let violations = improvement_verdict_violations(&verdict);
    if violations.is_empty() {
        Ok(verdict)
    } else {
        Err(ProposalError::Invalid(violations.join("; ")))
    }
}

/// 裁定违例核（规则 `recursion.improvement_verdict_sound`）：value 与分区必须复算，authority 永远 proposal。
pub fn improvement_verdict_violations(v: &ImprovementVerdict) -> Vec<String> {
    let mut out = Vec::new();
    if v.schema != SCHEMA_IMPROVEMENT_VERDICT {
        out.push(format!(
            "schema 必须是 `{SCHEMA_IMPROVEMENT_VERDICT}`，得到 `{}`",
            v.schema
        ));
    }
    if v.proposal.trim().is_empty() {
        out.push("proposal 不能为空".into());
    }
    if v.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    if v.authority != IMPROVEMENT_AUTHORITY {
        out.push(format!(
            "裁定 authority 必须是 `{IMPROVEMENT_AUTHORITY}`（动作半环留外部），得到 `{}`",
            v.authority
        ));
    }
    if !IMPROVEMENT_VERDICTS.contains(&v.value.as_str()) {
        out.push(format!("未知 value `{}`", v.value));
    }
    if let Some(u) = v.uncertainty {
        if !u.is_finite() || u < 0.0 {
            out.push("uncertainty 若非缺必非负有限（裁判误收率界）".into());
        }
    }
    let recomputed = recompute_verdict_value(&v.satisfied, &v.refuted, &v.missing);
    if v.value != recomputed {
        out.push(format!(
            "声明 value={} 与证据三态复算 {recomputed} 不一致（有反驳 ⇒ rejected，缺证据 ⇒ undetermined）",
            v.value
        ));
    }
    let mut partition: BTreeSet<&str> = BTreeSet::new();
    for (label, list) in [
        ("satisfied", &v.satisfied),
        ("refuted", &v.refuted),
        ("missing", &v.missing),
    ] {
        for item in list {
            if !partition.insert(item.as_str()) {
                out.push(format!("{label} 与其它类重叠或内部重复：`{item}`"));
            }
        }
    }
    let required: BTreeSet<&str> = v.requirements.iter().map(String::as_str).collect();
    if required.len() != v.requirements.len() {
        out.push("requirements 含重复需求".into());
    }
    if partition != required {
        out.push(
            "satisfied/refuted/missing 的并必须等于 requirements（逐需求分区，不漏不重）".into(),
        );
    }
    out
}

#[cfg(test)]
mod tests;
