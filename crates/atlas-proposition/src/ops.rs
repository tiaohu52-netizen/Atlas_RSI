//! 命题组件的五个纯函数操作：`define` / `attack` / `transfer` / `crystallize` / `reference`。
//!
//! 每个操作要么产出一份满足契约的记录，要么给出显式错误（缺输入 / 非法 / 未判定）。
//! 不加载模型、不执行前向、不替用户批准：`crystallize` 产出的规律永远 `authority = proposal`，
//! 只有 `reference` 在规律已被批准（`user_ratified`）且带锚点迁移不确定度界时才放行。

use crate::contract::{
    falsifier_violations, measurement_violations, provenance_violations, transfer_fields_violations,
};
use crate::{
    counterexample_violations, recompute_verdict, Counterexample, Domain, Falsifier, Law, LawReference, Measurement,
    Proposition, Provenance, Transfer, AUTHORITY_PROPOSAL, AUTHORITY_USER_RATIFIED,
    SCHEMA_COUNTEREXAMPLE, SCHEMA_LAW, SCHEMA_LAW_REFERENCE, SCHEMA_PROPOSITION, SCHEMA_TRANSFER,
    STATUS_DOMAIN_RESTRICTED, STATUS_PROPOSED, STATUS_SUPPORTED, VERDICT_REFUTED,
    VERDICT_SURVIVED, VERDICT_UNDETERMINED,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `atlas.proposition_define_request/1`。
pub const SCHEMA_DEFINE_REQUEST: &str = "atlas.proposition_define_request/1";
/// `atlas.proposition_attack_request/1`。
pub const SCHEMA_ATTACK_REQUEST: &str = "atlas.proposition_attack_request/1";
/// `atlas.proposition_transfer_request/1`。
pub const SCHEMA_TRANSFER_REQUEST: &str = "atlas.proposition_transfer_request/1";
/// `atlas.proposition_crystallize_request/1`。
pub const SCHEMA_CRYSTALLIZE_REQUEST: &str = "atlas.proposition_crystallize_request/1";
/// `atlas.proposition_reference_request/1`。
pub const SCHEMA_REFERENCE_REQUEST: &str = "atlas.proposition_reference_request/1";

/// 操作错误：缺输入 / 非法 / 未判定 / 需后端。装配层据此映射到 `ResultStatus`。
#[derive(Debug, Clone, PartialEq)]
pub enum PropositionError {
    /// 必需的输入缺失。
    Missing(String),
    /// 输入违反契约。
    Invalid(String),
    /// 合法但未判定（无支持证据 / 未批准 / 缺迁移 / 缺界）。
    Undetermined(String),
    /// 需要更大的枚举预算或后端（修正台账超出可枚举范围）。
    NeedsBackend(String),
}

impl PropositionError {
    /// 机器可读错误码。
    pub fn code(&self) -> &'static str {
        match self {
            PropositionError::Missing(_) => "needs_input",
            PropositionError::Invalid(_) => "invalid_input",
            PropositionError::Undetermined(_) => "undetermined",
            PropositionError::NeedsBackend(_) => "needs_backend",
        }
    }

    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            PropositionError::Missing(m)
            | PropositionError::Invalid(m)
            | PropositionError::Undetermined(m)
            | PropositionError::NeedsBackend(m) => m,
        }
    }
}

fn invalid(violations: Vec<String>) -> PropositionError {
    PropositionError::Invalid(violations.join("; "))
}

/// `define` 请求：声明一条命题。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DefineRequest {
    /// 命题 id。
    pub id: String,
    /// 人话陈述。
    pub statement: String,
    /// 公式。
    pub formula: String,
    /// 适用域。
    pub domain: Domain,
    /// 可证伪判据。
    pub falsifier: Falsifier,
}

/// `attack` 请求：用一个对象上的测量攻击命题。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttackRequest {
    /// 被攻击的命题。
    pub proposition: Proposition,
    /// 对象（artifact 路径 / id）。
    pub artifact: String,
    /// 对象摘要。
    pub artifact_digest: String,
    /// 测得的量（quantity 必须等于 falsifier.measurement）。
    pub measurement: Measurement,
    /// 命题公式在该对象上预测的期望值。
    pub expected: f64,
    /// 对象在各声明轴上的取值（可选；缩域需要，缺省 ⇒ 不猜）。
    #[serde(default)]
    pub object_axes: BTreeMap<String, String>,
    /// 出处。
    pub provenance: Provenance,
}

/// `transfer` 请求：在另一个锚点对象上测量规律的偏差。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransferRequest {
    /// 迁移锚点对象。
    pub anchor: String,
    /// 规律在锚点上预测的值。
    pub predicted: f64,
    /// 锚点上测得的值。
    pub measured: f64,
    /// 偏差的不确定度半宽（可选；缺省 ⇒ 规律不能成为参照）。
    #[serde(default)]
    pub uncertainty: Option<f64>,
}

/// `crystallize` 使用支持记录和反例提出规律。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CrystallizeRequest {
    /// 待评估的命题。
    pub proposition: Proposition,
    /// 攻击记录（按 verdict 分区：survived → 支撑，refuted → 反例，undetermined → 丢弃）。
    pub counterexamples: Vec<Counterexample>,
    /// 可选锚点迁移测量。
    #[serde(default)]
    pub transfer: Option<Transfer>,
}

/// `reference` 请求：把被批准的规律转为下游参照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReferenceRequest {
    /// 来源规律（必须 `user_ratified` 且带迁移不确定度界）。
    pub law: Law,
    /// 用户批准凭证（P11 信任修复：`user_ratified` 字符串不再单独放行）。
    ///
    /// 凭证必须与规律逐字段对上（id + 规范化摘要）且自身自摘要一致；缺凭证 ⇒
    /// `undetermined`（不冒充已批准）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratification: Option<crate::ratification::LawRatification>,
    /// 出处。
    pub provenance: Provenance,
}

/// 定义命题：校验 + 域规范形（轴取值排序去重），状态置 `proposed`。
pub fn define_proposition(req: DefineRequest) -> Result<Proposition, PropositionError> {
    let mut domain = req.domain;
    for values in domain.axes.values_mut() {
        values.sort();
        values.dedup();
    }
    let proposition = Proposition {
        schema: SCHEMA_PROPOSITION.into(),
        id: req.id,
        statement: req.statement,
        formula: req.formula,
        domain,
        falsifier: req.falsifier,
        status: STATUS_PROPOSED.into(),
        evidence: Vec::new(),
    };
    let violations = crate::proposition_violations(&proposition);
    if violations.is_empty() {
        Ok(proposition)
    } else {
        Err(invalid(violations))
    }
}

/// 攻击命题：复算判定，总是产出一条可复算记录（`undetermined` 也是合法结果）。
pub fn attack_proposition(req: AttackRequest) -> Result<Counterexample, PropositionError> {
    let mut violations = falsifier_violations("proposition.falsifier", &req.proposition.falsifier);
    violations.extend(measurement_violations("measurement", &req.measurement));
    violations.extend(provenance_violations("provenance", &req.provenance));
    if req.measurement.quantity != req.proposition.falsifier.measurement {
        violations.push(format!(
            "measurement.quantity `{}` 必须等于 falsifier.measurement `{}`",
            req.measurement.quantity, req.proposition.falsifier.measurement
        ));
    }
    if !req.expected.is_finite() {
        violations.push("expected 必须是有限数".into());
    }
    if req.artifact.trim().is_empty() {
        violations.push("artifact 不能为空".into());
    }
    if req.artifact_digest.trim().is_empty() {
        violations.push("artifact_digest 不能为空".into());
    }
    for (axis, value) in &req.object_axes {
        if axis.trim().is_empty() {
            violations.push("object_axes 含空轴名".into());
            continue;
        }
        match req.proposition.domain.axes.get(axis) {
            None => violations.push(format!(
                "object_axes[{axis}] 不在命题域声明中（轴未声明 ⇒ 无法判定对象在域内）"
            )),
            Some(values) if !values.iter().any(|allowed| allowed == value) => violations.push(format!(
                "object_axes[{axis}] = `{value}` 不在命题域允许集 {values:?} 内（域外对象不是该命题的反例）"
            )),
            Some(_) => {}
        }
    }
    if !violations.is_empty() {
        return Err(invalid(violations));
    }
    let verdict = recompute_verdict(&req.proposition.falsifier, &req.measurement, req.expected);
    Ok(Counterexample {
        schema: SCHEMA_COUNTEREXAMPLE.into(),
        proposition: req.proposition.id,
        proposition_formula: req.proposition.formula,
        artifact: req.artifact,
        artifact_digest: req.artifact_digest,
        object_axes: req.object_axes,
        falsifier: req.proposition.falsifier,
        measurement: req.measurement,
        expected: req.expected,
        verdict: verdict.into(),
        provenance: req.provenance,
    })
}

/// 锚点迁移：偏差 = |measured − predicted|，带可选不确定度界。
pub fn transfer_law(req: TransferRequest) -> Result<Transfer, PropositionError> {
    if !req.predicted.is_finite() || !req.measured.is_finite() {
        return Err(PropositionError::Invalid("predicted 与 measured 必须是有限数".into()));
    }
    let transfer = Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: req.anchor,
        deviation: (req.measured - req.predicted).abs(),
        uncertainty: req.uncertainty,
    };
    let violations = transfer_fields_violations("transfer", &transfer);
    if violations.is_empty() {
        Ok(transfer)
    } else {
        Err(invalid(violations))
    }
}

/// 有支持证据时提出规律。没有反例为 `supported`，有反例为 `domain_restricted`。
/// 权威永远是 `proposal`。`domain_restricted` 的收窄由 `counterexamples` 列表记录。
///
/// 2026-11-12（T1-06）：每个反例的 `verdict` 必须由 `falsifier/measurement/expected`
/// **现场复算**并相等——声明式 `survived` 不再被当作支撑；同一 `命题@对象` 若携带
/// 不同摘要或两种判定，直接拒绝（同名不证明同一）；falsifier 与命题不一致的反例
/// 也不得计为同一支撑（不同判据的判定不可互相顶替）。
pub fn crystallize_law(req: CrystallizeRequest) -> Result<Law, PropositionError> {
    let mut support = Vec::new();
    let mut support_records = Vec::new();
    let mut refuted = Vec::new();
    let mut seen: BTreeMap<String, (String, String)> = BTreeMap::new();
    for c in &req.counterexamples {
        let record_violations = counterexample_violations(c);
        if !record_violations.is_empty() {
            return Err(PropositionError::Invalid(format!(
                "反例 `{}@{}` 自身不自洽：{}",
                c.proposition,
                c.artifact,
                record_violations.join("; ")
            )));
        }
        if c.proposition != req.proposition.id {
            return Err(PropositionError::Invalid(format!(
                "反例 `{}` 攻击的是 `{}`，不是被结晶的命题 `{}`",
                c.artifact, c.proposition, req.proposition.id
            )));
        }
        if c.falsifier != req.proposition.falsifier {
            return Err(PropositionError::Invalid(format!(
                "反例 `{}@{}` 携带的 falsifier 与命题不一致；不同判据的判定不能计为同一支撑",
                c.proposition, c.artifact
            )));
        }
        if c.proposition_formula != req.proposition.formula {
            return Err(PropositionError::Invalid(format!(
                "反例 `{}@{}` 携带的公式 `{}` 与命题 `{}` 不一致或缺失；同 ID 不同公式不得计为同一支撑",
                c.proposition, c.artifact, c.proposition_formula, req.proposition.formula
            )));
        }
        let recomputed = recompute_verdict(&c.falsifier, &c.measurement, c.expected);
        if recomputed != c.verdict.as_str() {
            return Err(PropositionError::Invalid(format!(
                "反例 `{}@{}` 的 verdict `{}` 与按 falsifier/measurement/expected 复算的 `{}` 不一致；声明式支撑不被接受",
                c.proposition, c.artifact, c.verdict, recomputed
            )));
        }
        let key = format!("{}@{}", c.proposition, c.artifact);
        let entry = (c.artifact_digest.clone(), c.verdict.clone());
        if let Some((digest, verdict)) = seen.get(&key) {
            if digest != &entry.0 {
                return Err(PropositionError::Invalid(format!(
                    "同一支撑 `{key}` 携带不同对象摘要（{digest} vs {}）；同名不证明同一",
                    entry.0
                )));
            }
            if verdict != &entry.1 {
                return Err(PropositionError::Invalid(format!(
                    "同一支撑 `{key}` 同时被判 `{verdict}` 与 `{}`，不能计两次",
                    entry.1
                )));
            }
            continue;
        }
        seen.insert(key.clone(), entry);
        match c.verdict.as_str() {
            VERDICT_SURVIVED => {
                support.push(key);
                support_records.push(c.clone());
            }
            VERDICT_REFUTED => refuted.push(key),
            VERDICT_UNDETERMINED => {}
            other => {
                return Err(PropositionError::Invalid(format!("未知反例 verdict `{other}`")));
            }
        }
    }
    if support.is_empty() {
        return Err(PropositionError::Undetermined(
            "无幸存支撑，不能结晶规律（undetermined 反例既不支持也不证伪）".into(),
        ));
    }
    let status = if refuted.is_empty() { STATUS_SUPPORTED } else { STATUS_DOMAIN_RESTRICTED };
    let law = Law {
        schema: SCHEMA_LAW.into(),
        id: format!("law.{}", req.proposition.id),
        formula: req.proposition.formula,
        domain: req.proposition.domain,
        support,
        support_records,
        counterexamples: refuted,
        transfer: req.transfer,
        status: status.into(),
        authority: AUTHORITY_PROPOSAL.into(),
    };
    let violations = crate::law_violations(&law);
    if violations.is_empty() {
        Ok(law)
    } else {
        Err(invalid(violations))
    }
}

/// 规律参照：只在规律被批准、非证伪、带迁移且迁移带不确定度界时放行。
pub fn law_reference(req: ReferenceRequest) -> Result<LawReference, PropositionError> {
    let violations = crate::law_complete_violations(&req.law);
    if !violations.is_empty() {
        return Err(invalid(violations));
    }
    if req.law.authority != AUTHORITY_USER_RATIFIED {
        return Err(PropositionError::Undetermined(
            "规律未被用户批准（authority != user_ratified），不能成为参照".into(),
        ));
    }
    // P11 信任修复：`user_ratified` 字符串不再单独放行——批准必须有可复算凭证，
    // 且凭证与规律逐字段对上（id + 规范化摘要）。缺凭证 ⇒ undetermined，不冒充已批准。
    let Some(ratification) = &req.ratification else {
        return Err(PropositionError::Undetermined(
            "缺批准凭证（atlas.law_ratification/1）：`user_ratified` 字符串不能单独放行；\
             请先经 proposition.ratify 记录用户裁定"
                .into(),
        ));
    };
    let ratification_violations = crate::ratification::ratification_matches_law(ratification, &req.law);
    if !ratification_violations.is_empty() {
        return Err(invalid(ratification_violations));
    }
    let transfer = req.law.transfer.as_ref().ok_or_else(|| {
        PropositionError::Undetermined("规律缺锚点迁移测量，不能成为参照".into())
    })?;
    let uncertainty = transfer.uncertainty.ok_or_else(|| {
        PropositionError::Undetermined("锚点迁移缺不确定度界，不能成为参照".into())
    })?;
    let reference = LawReference {
        schema: SCHEMA_LAW_REFERENCE.into(),
        law: req.law.id,
        formula: req.law.formula,
        domain: req.law.domain,
        deviation: transfer.deviation,
        uncertainty,
        authority: AUTHORITY_USER_RATIFIED.into(),
        provenance: req.provenance,
    };
    let violations = crate::law_reference_violations(&reference);
    if violations.is_empty() {
        Ok(reference)
    } else {
        Err(invalid(violations))
    }
}
