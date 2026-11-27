//! `atlas.law_ledger/1`：规律台账的**持久化存储**与批准凭证检索（P11）。
//!
//! 台账此前只存在于调用方手拼的 JSON；`law_reference` 的批准凭证（P11 信任修复）
//! 也由调用方即席供给。本模块把台账落成**可持久化、可检索、可审计**的产物：
//!
//! - 每条 entry 是 `law + 可选 ratification 凭证`，凭证与规律在**入库时**就逐字段
//!   核对（摘要一致），入库即验证，不把坏条目洗进台账；
//! - `ledger_digest` 覆盖全部条目（规范化序列化），台账自身防篡改；
//! - 检索：`ratification_of(law)` 按规律 id 取凭证——`law_reference` 的批准检查
//!   从「调用方即席说有」升级为「台账里有且核对一致」。
//!
//! 边界：台账是**存储**，不是批准——写入条目的凭证仍然必须来自用户裁定产物
//! （`proposition.ratify`），本模块不生成凭证、不代用户批准。

use crate::contract::{canonical, sha256_text, Law};
use crate::ops::PropositionError;
use crate::ratification::{law_ratification_violations, ratification_matches_law, LawRatification};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 台账契约 id。
pub const SCHEMA_LAW_LEDGER: &str = "atlas.law_ledger/1";

/// 台账里的一条：规律 + 可选批准凭证（入库时已核对）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawLedgerEntry {
    /// 规律（规范化存储）。
    pub law: Law,
    /// 批准凭证（规律被批准后入库；与 `law` 摘要一致）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratification: Option<LawRatification>,
}

/// `atlas.law_ledger/1` 根对象：按规律 id 索引的可持久化台账。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawLedger {
    /// 格式版本。
    pub schema: String,
    /// 条目（按规律 id 排序，复算稳定）。
    pub entries: Vec<LawLedgerEntry>,
    /// 台账摘要（全部条目规范化序列化的 sha256；防篡改）。
    pub ledger_digest: String,
    /// 出处。
    pub provenance: String,
}

/// 单条入库校验：规律自洽 + 凭证（若在场）与规律逐字段一致。
fn entry_violations(entry: &LawLedgerEntry) -> Vec<String> {
    let mut out = crate::law_violations(&entry.law);
    match &entry.ratification {
        None => {}
        Some(ratification) => {
            out.extend(law_ratification_violations(ratification));
            out.extend(ratification_matches_law(ratification, &entry.law));
        }
    }
    out
}

/// 组装台账：逐条入库校验（坏条目具名拒绝，不洗进台账），按规律 id 排序，
/// 台账摘要覆盖全部条目。
pub fn build_ledger(
    entries: Vec<LawLedgerEntry>,
    provenance: &str,
) -> Result<LawLedger, PropositionError> {
    if provenance.trim().is_empty() {
        return Err(PropositionError::Invalid("provenance 不能为空".into()));
    }
    let mut by_id: BTreeMap<String, LawLedgerEntry> = BTreeMap::new();
    for entry in entries {
        let violations = entry_violations(&entry);
        if !violations.is_empty() {
            return Err(PropositionError::Invalid(format!(
                "规律 `{}` 入库被拒：{}",
                entry.law.id,
                violations.join("; ")
            )));
        }
        if by_id
            .insert(entry.law.id.clone(), entry)
            .is_some()
        {
            return Err(PropositionError::Invalid(format!(
                "规律 `{}` 重复入库（同一 id 只能有一条；缩域版本用新 id）",
                by_id.keys().last().unwrap()
            )));
        }
    }
    let entries: Vec<LawLedgerEntry> = by_id.into_values().collect();
    let ledger = LawLedger {
        schema: SCHEMA_LAW_LEDGER.into(),
        ledger_digest: String::new(),
        provenance: provenance.into(),
        entries,
    };
    let mut with_digest = ledger;
    with_digest.ledger_digest = digest_of(&with_digest);
    Ok(with_digest)
}

fn digest_of(ledger: &LawLedger) -> String {
    let mut copy = ledger.clone();
    copy.ledger_digest = String::new();
    sha256_text(&canonical(&copy))
}

/// 台账违例核：条目逐条自洽 + 摘要复算一致。
pub fn law_ledger_violations(ledger: &LawLedger) -> Vec<String> {
    let mut out = Vec::new();
    if ledger.schema != SCHEMA_LAW_LEDGER {
        out.push(format!(
            "schema 必须是 `{SCHEMA_LAW_LEDGER}`，得到 `{}`",
            ledger.schema
        ));
    }
    if ledger.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for entry in &ledger.entries {
        if !seen.insert(entry.law.id.as_str()) {
            out.push(format!("规律 `{}` 重复入库", entry.law.id));
        }
        out.extend(
            entry_violations(entry)
                .into_iter()
                .map(|message| format!("`{}`: {message}", entry.law.id)),
        );
    }
    if ledger.ledger_digest != digest_of(ledger) {
        out.push("台账摘要与内容不一致（台账被篡改）".into());
    }
    out
}

/// 检索：按规律 id 取入库条目（规律 + 已核对凭证）。
pub fn ratification_of<'a>(ledger: &'a LawLedger, law_id: &str) -> Option<&'a LawLedgerEntry> {
    ledger.entries.iter().find(|entry| entry.law.id == law_id)
}

#[cfg(test)]
mod tests;
