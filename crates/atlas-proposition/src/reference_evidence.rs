//! 将可采用的规律参照提供给后续证据比较。
//!
//! T20 引擎：`law/1` → `proposition.reference` → [`ReferenceAcceptance`] → **本模块** →
//! `envelope.assess` 参照槽 → 原先缺参照而 `undetermined` 的裁定变得可判。
//!
//! 接纳侧（[`crate::acceptance`]）只判域覆盖；本模块是**供给侧**：把一条已接纳
//! （`accepted = true`）的参照变成证据摘要里的一条**参照-backed 读数**，填进 envelope
//! 声明了、但直接测量缺失的必需统计量，再交 `envelope.assess` 复算判定。参照只携带
//! 不确定度界（[`ReferenceAcceptance::uncertainty`]），**不携带读数**——供给的读数
//! `value = None`、`status = referenced`、`uncertainty` 原样取自接纳，绝不发明数值或界。
//! 因此参照能使 `has` / `status_is` 由 unknown 转真（统计量在场且被接纳），不能替
//! `compare` 造出一个值；能否满足要求仍由 envelope 自己声明的 `accepted_statuses` /
//! `min_precision` / `truncation` 判定，本模块不替它放行。
//!
//! 数据驱动：调用方用 [`ReferenceSupply::statistic`] 声明「这条参照供给哪个统计量」，
//! 核不硬编码命题→统计量映射。直接测量优先：已在证据里在场的统计量不被参照覆盖。
//!
//! 供给必须是**同量**：`identity` 的量名 / 单位 / 估计量 / 范围与 `truncation` 必须与目标
//! requirement 逐项一致，量名还必须等于接纳记录的 `falsifier.measurement`。跨量（如
//! norm_scale 的规律供 intervene.nll）或缺口径一律拒绝，不产生已判结论。
//! 产物嵌入原始声明/证据/供给与增广证据，使规则 [`reference_evidence_violations`]
//! 能独立复算 `augmented` / `supplied` / `assessment`，手改任一结论即违例。

use std::collections::{BTreeMap, BTreeSet};

use atlas_envelope::schema::{
    SCHEMA_ANSWERABLE_ENVELOPE, SCHEMA_ANSWERABLE_REQUEST, SCHEMA_EVIDENCE_SUMMARY,
};
use atlas_envelope::{
    assess_answerability, AnswerableEnvelope, AnswerableRequest, EvidenceAssessment, EvidenceRef,
    EvidenceSummary, StatisticIdentity, StatisticRequirement, StatisticValue,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::acceptance::{reference_acceptance_violations, ReferenceAcceptance, SCHEMA_REFERENCE_ACCEPTANCE};
use crate::contract::{provenance_violations, Provenance};
use crate::ops::PropositionError;

/// schema id。
pub const SCHEMA_REFERENCE_EVIDENCE: &str = "atlas.reference_evidence/1";
/// 参照证据供给请求 schema id（装配端口契约；请求体即 [`ReferenceEvidenceRequest`]）。
pub const SCHEMA_REFERENCE_EVIDENCE_REQUEST: &str = "atlas.reference_evidence_request/1";
/// 参照-backed 读数的状态名（调用方须在要求的 `accepted_statuses` 里接纳它）。
pub const REFERENCE_STATUS: &str = "referenced";

/// 一条参照供给声明：哪条接纳参照供给哪个统计量（映射由调用方声明，核不硬编码）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceSupply {
    /// 参照接纳记录（须自洽；只有 `accepted = true` 才供给）。
    pub acceptance: ReferenceAcceptance,
    /// 该参照供给的统计量 id（必须是 envelope 声明的 requirement 统计量）。
    pub statistic: String,
    /// 参照所携带的统计量口径（量名 / 单位 / 估计量 / 范围 / 通路 / 条件 / 模型）。
    ///
    /// 必须与目标 requirement 的 identity 逐项一致；量名还必须等于
    /// `acceptance.falsifier.measurement`（源记录传递量）。缺口径或跨量 ⇒ 拒绝。
    ///
    /// 旧 `/1` 请求可能没有这一字段；反序列化为 `None`。**已接纳**的供给若缺它，
    /// 或源记录的 falsifier 缺失，一律拒绝，不产生已判结论。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<StatisticIdentity>,
    /// 参照读数的截断语义；必须与目标 `requirement.truncation` 一致。
    ///
    /// 参照不携带读数，因此不能把目标声明的截断语义冒充成自己的：
    /// 目标声明了截断而参照没有，或两者不同，都不供给。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation: Option<String>,
}

/// 参照证据供给请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceEvidenceRequest {
    /// 格式版本。
    pub schema: String,
    /// 待回答的证据范围声明。
    pub envelope: AnswerableEnvelope,
    /// 直接测量交来的证据摘要（缺失的统计量可由参照供给）。
    pub evidence: EvidenceSummary,
    /// 参照供给声明集。
    pub supplies: Vec<ReferenceSupply>,
    /// 出处。
    pub provenance: Provenance,
}

/// `atlas.reference_evidence/1` 根对象：参照供给后的增广证据与可判判定（嵌入输入供独立复算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceEvidence {
    /// 格式版本。
    pub schema: String,
    /// 内嵌原始请求（声明 / 证据 / 供给 / 出处）。
    pub request: ReferenceEvidenceRequest,
    /// 增广证据：原始读数 + 参照-backed 读数（必须等于复算）。
    pub augmented: EvidenceSummary,
    /// 实际由参照供给的统计量 id（排序；已接纳、声明在场且直接测量缺失，必须等于复算）。
    pub supplied: Vec<String>,
    /// 增广证据上的 `envelope.assess` 判定（必须等于复算）。
    pub assessment: EvidenceAssessment,
}

/// 输入违例（生产者与规则共用，单一实现）：声明/证据 schema + 出处 + 供给声明合法。
fn reference_evidence_input_violations(
    envelope: &AnswerableEnvelope,
    evidence: &EvidenceSummary,
    supplies: &[ReferenceSupply],
    provenance: &Provenance,
) -> Vec<String> {
    let mut out = Vec::new();
    if envelope.schema != SCHEMA_ANSWERABLE_ENVELOPE {
        out.push(format!(
            "envelope schema 必须是 `{SCHEMA_ANSWERABLE_ENVELOPE}`，得到 `{}`",
            envelope.schema
        ));
    }
    if evidence.schema != SCHEMA_EVIDENCE_SUMMARY {
        out.push(format!(
            "evidence schema 必须是 `{SCHEMA_EVIDENCE_SUMMARY}`，得到 `{}`",
            evidence.schema
        ));
    }
    out.extend(provenance_violations("provenance", provenance));
    let declared: BTreeSet<&str> = envelope
        .requirements
        .iter()
        .map(|requirement| requirement.identity.id.as_str())
        .collect();
    let requirement_by_stat: BTreeMap<&str, &StatisticRequirement> = envelope
        .requirements
        .iter()
        .map(|requirement| (requirement.identity.id.as_str(), requirement))
        .collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for supply in supplies {
        out.extend(reference_acceptance_violations(&supply.acceptance));
        if supply.statistic.trim().is_empty() {
            out.push("supply.statistic 不能为空".into());
        } else {
            if !declared.contains(supply.statistic.as_str()) {
                out.push(format!(
                    "supply.statistic `{}` 不是 envelope 声明的统计量",
                    supply.statistic
                ));
            }
            if !seen.insert(supply.statistic.as_str()) {
                out.push(format!("supply.statistic `{}` 重复声明", supply.statistic));
            }
            // 只有被接纳的参照才供给；未接纳的供给不产生结论，也不做口径核验。
            if supply.acceptance.accepted {
                let Some(identity) = supply.identity.as_ref() else {
                    out.push(format!(
                        "supply.identity 缺失：已接纳的参照供给 `{}` 必须携带统计量口径，不能产生已判结论",
                        supply.statistic
                    ));
                    continue;
                };
                let Some(falsifier) = supply.acceptance.falsifier.as_ref() else {
                    out.push(format!(
                        "acceptance.falsifier 缺失：已接纳的参照供给 `{}` 无法追溯源记录量名",
                        supply.statistic
                    ));
                    continue;
                };
                if let Some(requirement) = requirement_by_stat.get(supply.statistic.as_str()) {
                    let target = &requirement.identity;
                    if identity.id != supply.statistic {
                        out.push(format!(
                            "supply.identity.id `{}` 必须等于 statistic `{}`",
                            identity.id, supply.statistic
                        ));
                    }
                    if identity.quantity.trim().is_empty() {
                        out.push("supply.identity.quantity 不能为空（缺口径不供给）".into());
                    } else if identity.quantity != target.quantity {
                        out.push(format!(
                            "量名不一致：参照 `{}`，目标统计量要求 `{}`；跨量不得供作证据",
                            identity.quantity, target.quantity
                        ));
                    }
                    if identity.quantity != falsifier.measurement {
                        out.push(format!(
                            "参照量名 `{}` 与源记录 falsifier.measurement `{}` 不一致（传递量必须可追）",
                            identity.quantity, falsifier.measurement
                        ));
                    }
                    if identity.unit != target.unit {
                        out.push(format!(
                            "单位不一致：参照 {:?}，目标 {:?}（缺口径不供给）",
                            identity.unit, target.unit
                        ));
                    }
                    if identity.estimator != target.estimator {
                        out.push(format!(
                            "估计量不一致：参照 {:?}，目标 {:?}",
                            identity.estimator, target.estimator
                        ));
                    }
                    if identity.scope != target.scope {
                        out.push(format!(
                            "适用范围不一致：参照 {:?}，目标 {:?}",
                            identity.scope, target.scope
                        ));
                    }
                    if identity.pathway != target.pathway {
                        out.push(format!(
                            "通路口径不一致：参照 {:?}，目标 {:?}",
                            identity.pathway, target.pathway
                        ));
                    }
                    if identity.condition != target.condition {
                        out.push(format!(
                            "条件口径不一致：参照 {:?}，目标 {:?}（缺口径不供给）",
                            identity.condition, target.condition
                        ));
                    }
                    if identity.model != target.model {
                        out.push(format!(
                            "模型内容身份不一致：参照 {:?}，目标 {:?}",
                            identity.model, target.model
                        ));
                    }
                    if supply.truncation.as_deref() != requirement.truncation.as_deref() {
                        out.push(format!(
                            "截断语义不一致：参照 {:?}，目标 {:?}（参照不能冒充目标截断）",
                            supply.truncation, requirement.truncation
                        ));
                    }
                }
            }
        }
    }
    out
}

/// 参照供给纯计算：已接纳参照填进缺失的声明统计量（数据驱动，直接测量优先，不造值/界）。
fn compute_supply(
    envelope: &AnswerableEnvelope,
    evidence: &EvidenceSummary,
    supplies: &[ReferenceSupply],
) -> (EvidenceSummary, Vec<String>) {
    let requirement_by_stat: BTreeMap<&str, &StatisticRequirement> = envelope
        .requirements
        .iter()
        .map(|requirement| (requirement.identity.id.as_str(), requirement))
        .collect();
    let present: BTreeSet<&str> = evidence
        .statistics
        .iter()
        .map(|value| value.identity.id.as_str())
        .collect();
    let mut statistics = evidence.statistics.clone();
    let mut supplied: Vec<String> = Vec::new();
    for supply in supplies {
        if !supply.acceptance.accepted {
            continue;
        }
        let statistic = supply.statistic.as_str();
        if present.contains(statistic) {
            continue;
        }
        let Some(requirement) = requirement_by_stat.get(statistic) else {
            continue;
        };
        statistics.push(StatisticValue {
            identity: requirement.identity.clone(),
            status: REFERENCE_STATUS.into(),
            value: None,
            uncertainty: Some(supply.acceptance.uncertainty),
            truncation: supply.truncation.clone(),
            evidence: Some(EvidenceRef {
                id: supply.acceptance.proposition.clone(),
                schema: SCHEMA_REFERENCE_ACCEPTANCE.into(),
                digest: None,
            }),
        });
        supplied.push(supply.statistic.clone());
    }
    supplied.sort();
    let augmented = EvidenceSummary {
        schema: SCHEMA_EVIDENCE_SUMMARY.into(),
        id: format!("{}.referenced", evidence.id),
        model: evidence.model.clone(),
        statistics,
    };
    (augmented, supplied)
}

/// 由增广证据构造 `envelope.assess` 请求（id 确定性派生，供生产者与规则同口径复算）。
fn assessment_request(envelope: &AnswerableEnvelope, augmented: &EvidenceSummary) -> AnswerableRequest {
    AnswerableRequest {
        schema: SCHEMA_ANSWERABLE_REQUEST.into(),
        id: augmented.id.clone(),
        envelope: envelope.clone(),
        evidence: augmented.clone(),
    }
}

/// 参照证据供给纯生产者：接纳参照 → 增广证据 → `envelope.assess` 判定（可独立复算）。
pub fn supply_reference_evidence(
    req: ReferenceEvidenceRequest,
) -> Result<ReferenceEvidence, PropositionError> {
    let violations = reference_evidence_input_violations(
        &req.envelope,
        &req.evidence,
        &req.supplies,
        &req.provenance,
    );
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    let (augmented, supplied) = compute_supply(&req.envelope, &req.evidence, &req.supplies);
    let assessment = assess_answerability(&assessment_request(&req.envelope, &augmented))
        .map_err(PropositionError::Invalid)?;
    let report = ReferenceEvidence {
        schema: SCHEMA_REFERENCE_EVIDENCE.into(),
        request: req,
        augmented,
        supplied,
        assessment,
    };
    let violations = reference_evidence_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(PropositionError::Invalid(violations.join("; ")))
    }
}

/// 参照供给违例核（规则 `proposition.reference_evidence_sound`）：增广证据 / 供给集 / 判定必须复算。
pub fn reference_evidence_violations(r: &ReferenceEvidence) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_REFERENCE_EVIDENCE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_REFERENCE_EVIDENCE}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(reference_evidence_input_violations(
        &r.request.envelope,
        &r.request.evidence,
        &r.request.supplies,
        &r.request.provenance,
    ));
    let (augmented, supplied) =
        compute_supply(&r.request.envelope, &r.request.evidence, &r.request.supplies);
    if r.augmented != augmented {
        out.push("augmented 证据与参照供给复算不一致（参照-backed 读数须由接纳复算）".into());
    }
    if r.supplied != supplied {
        out.push(format!(
            "supplied {:?} 与参照供给复算 {:?} 不一致",
            r.supplied, supplied
        ));
    }
    match assess_answerability(&assessment_request(&r.request.envelope, &augmented)) {
        Ok(assessment) => {
            if r.assessment != assessment {
                out.push(
                    "assessment 与 envelope.assess 复算不一致（参照供给后的判定必须复算）".into(),
                );
            }
        }
        Err(error) => out.push(format!("envelope.assess 复算失败：{error}")),
    }
    out
}

#[cfg(test)]
mod tests;
