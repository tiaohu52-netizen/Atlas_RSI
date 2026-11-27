//! 检查规律的适用范围能否为给定命题提供参照。
//!
//! `proposition.reference` 供给 [`LawReference`]（被批准、带界的规律参照）；本模块是
//! **接纳侧**：给定一份参照与一条目标命题，判规律域是否**覆盖**命题域（[`domain_covers`]）。
//! 覆盖 ⇒ 接纳（`accepted = true`），原先缺参照而 `undetermined` 的裁定获得参照、变得可判；
//! 不覆盖 ⇒ 不接纳，**域外不外推**。这是「规律 → 参照 → 可判面扩张」的闸门。
//!
//! 接纳记录嵌入两域，使规则 [`reference_acceptance_violations`] 能独立复算 `accepted`，
//! 手改接纳结论即违例。本模块只判域匹配，不执行模型、不替用户批准规律、不造阈值/界。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{
    domain_violations, falsifier_violations, law_reference_violations, proposition_violations,
    provenance_violations, Domain, Falsifier, LawReference, Proposition, Provenance,
};
use crate::domain::domain_covers;
use crate::ops::PropositionError;

/// schema id。
pub const SCHEMA_REFERENCE_ACCEPTANCE: &str = "atlas.reference_acceptance/1";

/// 参照接纳请求 schema id（装配端口契约；请求体即 [`AcceptReferenceRequest`]）。
pub const SCHEMA_ACCEPT_REFERENCE_REQUEST: &str = "atlas.accept_reference_request/1";

/// `atlas.reference_acceptance/1` 根对象：一次参照接纳的域匹配判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceAcceptance {
    /// 格式版本。
    pub schema: String,
    /// 来源规律 id。
    pub law: String,
    /// 目标命题 id。
    pub proposition: String,
    /// 参照域（嵌入使规则可独立复算覆盖）。
    pub law_domain: Domain,
    /// 目标命题域。
    pub proposition_domain: Domain,
    /// 目标命题的可证伪判据（源记录）：`falsifier.measurement` 即参照所测的**量名**。
    ///
    /// 参照供给必须携带同名量（见 [`crate::reference_evidence::ReferenceSupply`]）；
    /// 量名不同（如 norm_scale 的规律供 intervene.nll）不得作为该统计量的证据。
    ///
    /// 旧 `/1` 记录可能没有这一字段；反序列化为 `None`。**已接纳**的记录若缺它，
    /// [`reference_acceptance_violations`] 会拒绝，不能凭缺失口径产生已判结论。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub falsifier: Option<Falsifier>,
    /// 接纳结论（必须等于 [`domain_covers`] 复算）。
    pub accepted: bool,
    /// 参照携带的不确定度界（接纳后供下游可判记账）。
    pub uncertainty: f64,
    /// 人话理由（接纳 / 不接纳的原因）。
    pub reason: String,
    /// 出处。
    pub provenance: Provenance,
}

/// 参照接纳请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AcceptReferenceRequest {
    /// 待接纳的规律参照（须已批准、带界）。
    pub reference: LawReference,
    /// 目标命题（提供待匹配的域）。
    pub proposition: Proposition,
    /// 出处。
    pub provenance: Provenance,
}

/// 参照接纳纯生产者：复算域覆盖，产出可独立复算的接纳记录。
pub fn accept_reference(req: AcceptReferenceRequest) -> Result<ReferenceAcceptance, PropositionError> {
    let mut violations = law_reference_violations(&req.reference);
    violations.extend(proposition_violations(&req.proposition));
    violations.extend(provenance_violations("provenance", &req.provenance));
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    let accepted = domain_covers(&req.reference.domain, &req.proposition.domain);
    let reason = if accepted {
        "规律域覆盖命题域：参照可接纳，缺参照的 undetermined 可转可判".to_string()
    } else {
        "规律域不覆盖命题域（家族不同或轴取值未被覆盖）：域外不外推，参照不接纳".to_string()
    };
    let acceptance = ReferenceAcceptance {
        schema: SCHEMA_REFERENCE_ACCEPTANCE.into(),
        law: req.reference.law,
        proposition: req.proposition.id,
        law_domain: req.reference.domain,
        proposition_domain: req.proposition.domain,
        falsifier: Some(req.proposition.falsifier),
        accepted,
        uncertainty: req.reference.uncertainty,
        reason,
        provenance: req.provenance,
    };
    let violations = reference_acceptance_violations(&acceptance);
    if violations.is_empty() {
        Ok(acceptance)
    } else {
        Err(PropositionError::Invalid(violations.join("; ")))
    }
}

/// 接纳违例核（规则 `proposition.reference_acceptance_sound`）：接纳结论必须由域覆盖复算。
pub fn reference_acceptance_violations(a: &ReferenceAcceptance) -> Vec<String> {
    let mut out = Vec::new();
    if a.schema != SCHEMA_REFERENCE_ACCEPTANCE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_REFERENCE_ACCEPTANCE}`，得到 `{}`",
            a.schema
        ));
    }
    if a.law.trim().is_empty() {
        out.push("law 不能为空".into());
    }
    if a.proposition.trim().is_empty() {
        out.push("proposition 不能为空".into());
    }
    out.extend(domain_violations("law_domain", &a.law_domain));
    out.extend(domain_violations("proposition_domain", &a.proposition_domain));
    match &a.falsifier {
        Some(falsifier) => out.extend(falsifier_violations("falsifier", falsifier)),
        None if a.accepted => out.push(
            "falsifier 缺失：已接纳的参照必须携带源记录判据（量名可追），不能产生已判结论"
                .into(),
        ),
        None => {}
    }
    let recomputed = domain_covers(&a.law_domain, &a.proposition_domain);
    if a.accepted != recomputed {
        out.push(format!(
            "声明 accepted={} 与域覆盖复算 {recomputed} 不一致（域内接纳，域外不外推）",
            a.accepted
        ));
    }
    if !a.uncertainty.is_finite() || a.uncertainty < 0.0 {
        out.push("uncertainty 必须是非负有限数（参照必须带界）".into());
    }
    if a.reason.trim().is_empty() {
        out.push("reason 不能为空".into());
    }
    out.extend(provenance_violations("provenance", &a.provenance));
    out
}

#[cfg(test)]
mod tests;
