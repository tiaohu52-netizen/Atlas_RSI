//! 证伪实际缩域（T1-07）：把被证伪的点从规律适用域中剔除，保留规律与原始反例。
//!
//! 与 [`crate::revision`] 的「撤回承诺」不同，本模块**不撤回规律**：它只在域上做事，
//! 产出 `status = domain_restricted`、`authority = proposal` 的新规律。审批与锚点迁移
//! 仍是成为参照的前置条件——缩域不会自动升级权威，也不会自动产生参照。
//!
//! # 为什么是保守子集
//!
//! 域只能表达有限取值集的乘积，不能表达「全集减一点」或补集的并。因此收窄按轴剔值：
//! 声明几个轴就删掉这几个取值；结果是真实剩余域的**保守子集**（会连带剔除其它轴上
//! 同值的组合）。它只会更窄，绝不会把已证伪的点重新放回域内。轴未声明（全集）⇒ 无法
//! 安全表达，保持 `undetermined`；某轴剔空 ⇒ 同样不产出。
//!
//! # 支撑反查
//!
//! `support` 里的每条反例都现场复算 verdict（[`counterexample_violations`]），并要求
//! `survived`、属于同一命题、且对象轴取值落在收窄后的域内。声明式支撑不被接受。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{
    counterexample_violations, provenance_violations, proposition_violations, Counterexample,
    Domain, Law, Proposition, Provenance, AUTHORITY_PROPOSAL, SCHEMA_LAW, STATUS_DOMAIN_RESTRICTED,
    VERDICT_REFUTED, VERDICT_SURVIVED,
};
use crate::ops::PropositionError;

/// `atlas.proposition_restrict_domain_request/1`。
pub const SCHEMA_RESTRICT_DOMAIN_REQUEST: &str = "atlas.proposition_restrict_domain_request/1";
/// `atlas.domain_restriction/1`。
pub const SCHEMA_DOMAIN_RESTRICTION: &str = "atlas.domain_restriction/1";

/// `restrict_domain` 请求：证伪反例 + 收窄后域内的支持证据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RestrictDomainRequest {
    /// 被证伪的命题（提供原始域、公式与 id）。
    pub proposition: Proposition,
    /// 触发缩域的证伪反例（必须 `refuted`，且带对象轴取值）。
    pub counterexample: Counterexample,
    /// 收窄后域内的支持证据（至少一条；必须 `survived` 且落在新域内）。
    #[serde(default)]
    pub support: Vec<Counterexample>,
    /// 出处。
    pub provenance: Provenance,
}

/// `atlas.domain_restriction/1`：缩域的中间态，嵌入原始反例与收窄前后两份域。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DomainRestriction {
    /// 格式版本。
    pub schema: String,
    /// 被证伪的命题 id。
    pub proposition: String,
    /// 缩域后的规律提案（`status = domain_restricted`，`authority = proposal`）。
    pub law: Law,
    /// 收窄前的域。
    pub original_domain: Domain,
    /// 收窄后的域（`original_domain` 的保守子集）。
    pub restricted_domain: Domain,
    /// 被剔除的轴取值（轴名 → 剔除的取值）。
    pub excluded: BTreeMap<String, Vec<String>>,
    /// 触发缩域的原始反例（原样保留）。
    pub counterexample: Counterexample,
    /// 收窄后域内的支持证据（已复算、已去重）。
    pub support: Vec<Counterexample>,
    /// 权威：缩域永远是提案，参照仍需用户批准与带界迁移。
    pub authority: String,
    /// 出处。
    pub provenance: Provenance,
}

/// 把对象轴取值压成稳定的 id 片段（只留字母数字与下划线）。
fn point_label(point: &BTreeMap<String, String>) -> String {
    let clean = |text: &str| {
        text.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect::<String>()
    };
    point
        .iter()
        .map(|(axis, value)| format!("{}={}", clean(axis), clean(value)))
        .collect::<Vec<_>>()
        .join(".")
}

/// 证伪缩域纯生产者：一个被证伪的点 + 收窄后域内的支持证据 → 收窄后的规律提案。
///
/// 不猜：缺对象轴 / 轴未受限 / 剔除后为空 / 无支持证据 ⇒ `undetermined`，不产出规律。
pub fn restrict_domain(req: RestrictDomainRequest) -> Result<DomainRestriction, PropositionError> {
    let mut violations = proposition_violations(&req.proposition);
    violations.extend(counterexample_violations(&req.counterexample));
    for support in &req.support {
        violations.extend(counterexample_violations(support));
    }
    violations.extend(provenance_violations("provenance", &req.provenance));
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    if req.counterexample.proposition != req.proposition.id {
        return Err(PropositionError::Invalid(format!(
            "反例攻击的是 `{}`，不是被缩域的命题 `{}`",
            req.counterexample.proposition, req.proposition.id
        )));
    }
    if req.counterexample.falsifier != req.proposition.falsifier {
        return Err(PropositionError::Invalid(
            "反例携带的 falsifier 与被缩域命题不一致：判定不能跨判据借用".into(),
        ));
    }
    if req.counterexample.proposition_formula != req.proposition.formula {
        return Err(PropositionError::Invalid(format!(
            "反例携带的公式 `{}` 与被缩域命题 `{}` 不一致或缺失；同 ID 不同公式不得用于缩域",
            req.counterexample.proposition_formula, req.proposition.formula
        )));
    }
    if req.counterexample.verdict != VERDICT_REFUTED {
        return Err(PropositionError::Undetermined(format!(
            "反例判定为 `{}`，未证伪命题；缩域只在 refuted 时发生（survived/undetermined 不缩域）",
            req.counterexample.verdict
        )));
    }
    if req.counterexample.object_axes.is_empty() {
        return Err(PropositionError::Undetermined(
            "object_axes_absent: 反例未声明对象轴取值，无法定位被证伪的点".into(),
        ));
    }

    for (axis, value) in &req.counterexample.object_axes {
        match req.proposition.domain.axes.get(axis) {
            None => {
                return Err(PropositionError::Undetermined(format!(
                    "axis_unbounded: 轴 `{axis}` 未在命题域中受限，无法表达「全集减一点」"
                )))
            }
            Some(values) if !values.iter().any(|allowed| allowed == value) => {
                return Err(PropositionError::Invalid(format!(
                    "point_outside_domain: object_axes[{axis}] = `{value}` 不在域允许集 {values:?} 内"
                )))
            }
            Some(_) => {}
        }
    }

    let restricted = crate::domain::domain_without_point(
        &req.proposition.domain,
        &req.counterexample.object_axes,
    )
    .ok_or_else(|| {
        PropositionError::Undetermined(
            "domain_not_expressible: 剔除后域为空或无法用有限取值集表达".into(),
        )
    })?;

    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut support_ids = Vec::new();
    let mut support_records = Vec::new();
    let refuted_key =
        format!("{}@{}", req.counterexample.proposition, req.counterexample.artifact);
    for support in &req.support {
        if support.proposition != req.proposition.id {
            return Err(PropositionError::Invalid(format!(
                "支撑 `{}` 攻击的是 `{}`，不是被缩域的命题 `{}`",
                support.artifact, support.proposition, req.proposition.id
            )));
        }
        if support.falsifier != req.proposition.falsifier {
            return Err(PropositionError::Invalid(format!(
                "支撑 `{}` 携带的 falsifier 与命题不一致，不能为收窄后的规律作证",
                support.artifact
            )));
        }
        if support.proposition_formula != req.proposition.formula {
            return Err(PropositionError::Invalid(format!(
                "支撑 `{}` 携带的公式 `{}` 与命题 `{}` 不一致或缺失，不能为收窄后的规律作证",
                support.artifact, support.proposition_formula, req.proposition.formula
            )));
        }
        if support.verdict != VERDICT_SURVIVED {
            return Err(PropositionError::Undetermined(format!(
                "support_not_survived: 支撑 `{}` 判定为 `{}`，不能支撑收窄后的规律",
                support.artifact, support.verdict
            )));
        }
        let key = format!("{}@{}", support.proposition, support.artifact);
        if key == refuted_key {
            return Err(PropositionError::Invalid(format!(
                "`{key}` 同时出现在 support 与 counterexamples；同一对象不能既支撑又证伪"
            )));
        }
        for (axis, values) in &restricted.axes {
            match support.object_axes.get(axis) {
                None => {
                    return Err(PropositionError::Undetermined(format!(
                        "support_axis_absent: 支撑 `{}` 缺轴 `{axis}` 的取值，无法确认它在收窄后的域内",
                        support.artifact
                    )))
                }
                Some(value) if !values.contains(value) => {
                    return Err(PropositionError::Invalid(format!(
                        "support_outside_restricted_domain: 支撑 `{}` 的 {axis} = `{value}` 位于收窄后域外",
                        support.artifact
                    )))
                }
                Some(_) => {}
            }
        }
        if let Some(digest) = seen.get(&key) {
            if digest != &support.artifact_digest {
                return Err(PropositionError::Invalid(format!(
                    "同一支撑 `{key}` 携带不同对象摘要（{digest} vs {}）；同名不证明同一",
                    support.artifact_digest
                )));
            }
            continue;
        }
        seen.insert(key.clone(), support.artifact_digest.clone());
        support_ids.push(key);
        support_records.push(support.clone());
    }
    if support_ids.is_empty() {
        return Err(PropositionError::Undetermined(
            "no_surviving_support: 收窄后的域内没有幸存支撑，不能产出规律".into(),
        ));
    }

    let excluded: BTreeMap<String, Vec<String>> = req
        .counterexample
        .object_axes
        .iter()
        .map(|(axis, value)| (axis.clone(), vec![value.clone()]))
        .collect();
    let law = Law {
        schema: SCHEMA_LAW.into(),
        id: format!("{}.restricted.{}", req.proposition.id, point_label(&req.counterexample.object_axes)),
        formula: req.proposition.formula.clone(),
        domain: restricted.clone(),
        support: support_ids,
        support_records: support_records.clone(),
        counterexamples: vec![refuted_key],
        transfer: None,
        status: STATUS_DOMAIN_RESTRICTED.into(),
        authority: AUTHORITY_PROPOSAL.into(),
    };
    let violations = crate::law_violations(&law);
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }

    Ok(DomainRestriction {
        schema: SCHEMA_DOMAIN_RESTRICTION.into(),
        proposition: req.proposition.id,
        law,
        original_domain: req.proposition.domain,
        restricted_domain: restricted,
        excluded,
        counterexample: req.counterexample,
        support: support_records,
        authority: AUTHORITY_PROPOSAL.into(),
        provenance: req.provenance,
    })
}

#[cfg(test)]
mod tests;
