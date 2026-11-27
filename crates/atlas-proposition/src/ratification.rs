//! `atlas.law_ratification/1`：用户批准规律的**凭证产物**（P11 信任修复）。
//!
//! `law_reference` 此前只读 `authority == "user_ratified"` 字符串——批准没有凭证，
//! 任何手写字符串都能让一条"已批准"规律成为下游参照。本模块把批准写成可复算的
//! 凭证：绑定规律的规范化摘要 + 裁定者 + 裁定记录指针 + code_version，自摘要
//! 让凭证自身也防篡改。`reference` 只在凭证与规律逐字段对上时放行；缺凭证 ⇒
//! `undetermined`（不冒充已批准）。
//!
//! 项目约束：批准永远是用户的动作（由调用方执行）。本组件只**记录**用户已做出的
//! 裁定（裁定者与记录指针由调用方供给），不替用户批准；凭证可审计、可复算，
//! 但不构成执行授权。

use crate::contract::{canonical, law_complete_violations, sha256_text, Law, Provenance, AUTHORITY_USER_RATIFIED};
use crate::ops::PropositionError;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 凭证契约 id。
pub const SCHEMA_LAW_RATIFICATION: &str = "atlas.law_ratification/1";
/// 请求契约 id（装配端口契约；请求体即 [`RatifyRequest`]）。
pub const SCHEMA_RATIFY_REQUEST: &str = "atlas.proposition_ratify_request/1";
/// 凭证权威：记录用户裁定（区别于规律的 `proposal` / `user_ratified` 状态词表）。
pub const RATIFICATION_AUTHORITY: &str = "user";

/// `atlas.proposition_ratify_request/1`：记录一次用户批准。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RatifyRequest {
    /// 格式版本。
    pub schema: String,
    /// 被批准的规律（须已是 `user_ratified` 状态且带迁移界——凭证记录的对象）。
    pub law: Law,
    /// 裁定者（人 / 角色，非空）。
    pub adjudicator: String,
    /// 裁定记录指针（会议纪要 / 工单 / 会话产物，非空）。
    pub reference: String,
    /// 批准时的仪器构建版本（code_version 变化后凭证须重新确认）。
    pub code_version: String,
    /// 出处。
    pub provenance: Provenance,
}

/// `atlas.law_ratification/1` 根对象：自摘要防篡改的批准凭证。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawRatification {
    /// 格式版本。
    pub schema: String,
    /// 被批准规律的 id。
    pub law: String,
    /// 被批准规律的规范化 sha256（`reference` 据此核对凭证与规律同一）。
    pub law_digest: String,
    /// 裁定者。
    pub adjudicator: String,
    /// 裁定记录指针。
    pub reference: String,
    /// 批准时的仪器构建版本。
    pub code_version: String,
    /// 权威：恒 `user`（这是用户动作的记录）。
    pub authority: String,
    /// 出处。
    pub provenance: Provenance,
    /// 凭证自摘要（`digest` 置空后的规范化 sha256）。
    pub digest: String,
}

fn empty_digest_violations(r: &LawRatification) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_LAW_RATIFICATION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_LAW_RATIFICATION}`，得到 `{}`",
            r.schema
        ));
    }
    if r.law.trim().is_empty() {
        out.push("law 不能为空".into());
    }
    if !crate::contract::is_sha256_digest(&r.law_digest) {
        out.push("law_digest 不是 sha256 摘要".into());
    }
    for (name, value) in [
        ("adjudicator", &r.adjudicator),
        ("reference", &r.reference),
        ("code_version", &r.code_version),
    ] {
        if value.trim().is_empty() {
            out.push(format!("{name} 不能为空（批准必须可追溯到人与记录）"));
        }
    }
    if r.authority != RATIFICATION_AUTHORITY {
        out.push(format!(
            "authority 必须是 `{RATIFICATION_AUTHORITY}`（这是用户动作的记录，不是代理自批）"
        ));
    }
    if r.provenance.session.trim().is_empty() || r.provenance.operation.trim().is_empty() {
        out.push("provenance 的 session / operation 不能为空".into());
    }
    out
}

fn digest_of(r: &LawRatification) -> String {
    let mut copy = r.clone();
    copy.digest = String::new();
    sha256_text(&canonical(&copy))
}

/// 记录一次用户批准：规律须自洽、已 `user_ratified` 且带迁移界；凭证自摘要绑定。
pub fn ratify_law(req: RatifyRequest) -> Result<LawRatification, PropositionError> {
    if req.schema != SCHEMA_RATIFY_REQUEST {
        return Err(PropositionError::Invalid(format!(
            "schema 必须是 `{SCHEMA_RATIFY_REQUEST}`，得到 `{}`",
            req.schema
        )));
    }
    let mut violations = empty_digest_violations(&LawRatification {
        schema: SCHEMA_LAW_RATIFICATION.into(),
        law: req.law.id.clone(),
        law_digest: String::new(),
        adjudicator: req.adjudicator.clone(),
        reference: req.reference.clone(),
        code_version: req.code_version.clone(),
        authority: RATIFICATION_AUTHORITY.into(),
        provenance: req.provenance.clone(),
        digest: String::new(),
    })
    .into_iter()
    .filter(|message| !message.contains("law_digest"))
    .collect::<Vec<_>>();
    if req.law.authority != AUTHORITY_USER_RATIFIED {
        violations.push(format!(
            "被批准规律的 authority 必须已是 `{AUTHORITY_USER_RATIFIED}`（凭证记录批准，不代批准）"
        ));
    }
    violations.extend(law_complete_violations(&req.law));
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    let ratification = LawRatification {
        schema: SCHEMA_LAW_RATIFICATION.into(),
        law: req.law.id.clone(),
        law_digest: sha256_text(&canonical(&req.law)),
        adjudicator: req.adjudicator,
        reference: req.reference,
        code_version: req.code_version,
        authority: RATIFICATION_AUTHORITY.into(),
        provenance: req.provenance,
        digest: String::new(),
    };
    let mut with_digest = ratification;
    with_digest.digest = digest_of(&with_digest);
    Ok(with_digest)
}

/// 凭证违例核（结构 + 自摘要；规律同一性由 [`ratification_matches_law`] 在消费点核对）。
pub fn law_ratification_violations(r: &LawRatification) -> Vec<String> {
    let mut out = empty_digest_violations(r);
    if r.digest != digest_of(r) {
        out.push("凭证自摘要与内容不一致（凭证被篡改）".into());
    }
    out
}

/// 凭证与规律的同一性核对：`reference` 放行前的最后一道闸。
pub fn ratification_matches_law(r: &LawRatification, law: &Law) -> Vec<String> {
    let mut out = law_ratification_violations(r);
    if r.law != law.id {
        out.push(format!(
            "凭证记录的是规律 `{}`，被参照的是 `{}`",
            r.law, law.id
        ));
    }
    let recomputed_digest = sha256_text(&canonical(law));
    if r.law_digest != recomputed_digest {
        out.push(format!(
            "凭证的 law_digest 与规律重算摘要不一致（凭证与规律不是同一内容）"
        ));
    }
    out
}

#[cfg(test)]
mod tests;
