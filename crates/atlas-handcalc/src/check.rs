//! Independent recomputation of a hand-calc loop.
//!
//! The point of this module: **do not trust what the loop says about itself.**
//! The declared status in `loop.json` is re-derived from the ledger, the
//! session and the receipts; every digest is recomputed; and the session /
//! obligation rules are re-run through the existing atlas-check rules.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::edges::{derive_edges, edge_id, EdgeContext};
use crate::store::{self, HandcalcStore};
use crate::{
    HandcalcCheckReport, HandcalcError, HandcalcEvidence, HandcalcLoop, HandcalcReceipt,
    HandcalcRecomputed, HandcalcViolation, SCHEMA_HANDCALC_CHECK_REPORT,
};

/// The atlas-check rule that guards a session manifest.
pub const RULE_SESSION: &str = "session.entries_consistent";
/// The atlas-check rule that guards an obligation ledger.
pub const RULE_LEDGER: &str = "process.obligation_ledger_consistent";
/// The atlas-check rule that guards an obligation report.
pub const RULE_REPORT: &str = "process.obligation_report_consistent";

fn violation(
    code: &str,
    path: &str,
    message: impl Into<String>,
    unlock: impl Into<String>,
) -> HandcalcViolation {
    HandcalcViolation {
        code: code.to_string(),
        path: path.to_string(),
        message: message.into(),
        unlock: unlock.into(),
    }
}

/// Run one atlas-check lint rule over one artifact.
///
/// Returns `None` when the rule did not run at all — that is a failure, not
/// a pass: a check that never executed must never be reported as green.
fn run_rule(kind: &str, artifact: &Value, rule_id: &str) -> Option<(bool, Vec<String>)> {
    let report = atlas_check::check_artifact(kind, artifact);
    for entry in report.checks {
        if entry.name == format!("lint:{rule_id}") {
            return Some((entry.ok, entry.details));
        }
    }
    None
}

/// Recompute one loop from its bytes on disk.
pub fn recompute(
    store: &HandcalcStore,
    loop_id: &str,
) -> Result<HandcalcCheckReport, HandcalcError> {
    let dir = store.loop_dir(loop_id)?;
    if !dir.exists() {
        return Err(HandcalcError::NotFound(format!("loop {loop_id} 不存在")));
    }
    let manifest: HandcalcLoop = store::read_json(&dir.join("loop.json"))?;
    let session: atlas_session::Session = store::read_json(&dir.join("session.json"))?;
    let ledger: atlas_process::ObligationLedger = store::read_json(&dir.join("ledger.json"))?;

    let mut violations: Vec<HandcalcViolation> = Vec::new();
    let mut receipt_chain_ok = true;
    let mut evidence_digests_ok = true;
    let mut ledger_rules_ok = true;
    let mut session_rules_ok = true;
    let mut budget_ok = true;

    // ---------------------------------------------------------------- evidence
    let mut known_refs: BTreeSet<String> = BTreeSet::new();
    for (name, path) in store::list_files(&dir.join("evidence"))? {
        let bytes = store::read_bytes(&path)?;
        let digest = store::digest_bytes(&bytes);
        let expected = format!("{}.json", digest.trim_start_matches("sha256:"));
        if name != expected {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_digest_mismatch",
                &name,
                format!(
                    "证据文件 {name} 的内容摘要是 {digest}，与文件名声明的 {expected} 不一致：证据被改过或写坏了"
                ),
                "用 atlas handcalc step 重新提交这份证据；不要手改证据文件",
            ));
        }
        let record: HandcalcEvidence = match serde_json::from_slice(&bytes) {
            Ok(record) => record,
            Err(error) => {
                evidence_digests_ok = false;
                violations.push(violation(
                    "evidence_unparsable",
                    &name,
                    format!("证据文件 {name} 无法按 atlas.handcalc_evidence/1 解析：{error}"),
                    "用 atlas handcalc step 重新提交这份证据；不要手改证据文件",
                ));
                continue;
            }
        };
        known_refs.insert(digest.clone());
        if record.loop_id != manifest.id {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_loop_mismatch",
                &name,
                format!(
                    "证据文件 {name} 属于 loop {}，但当前 loop 是 {}",
                    record.loop_id, manifest.id
                ),
                "把别的 loop 的证据放回它自己的目录",
            ));
        }
        if record.atlas_computed {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_atlas_computed",
                &name,
                format!("证据文件 {name} 声明 atlas_computed=true：手算证据不得声称由 Atlas 算出"),
                "把 atlas_computed 改回 false 并重新提交",
            ));
        }
        if record.producer.kind != "external" {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_producer_kind",
                &name,
                format!(
                    "证据文件 {name} 的 producer.kind 是 {}，只能是 external",
                    record.producer.kind
                ),
                "写明外部来源：producer.kind 固定为 external",
            ));
        }
        if record.status == "ok" && record.value.is_none() {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_ok_without_value",
                &name,
                format!("证据文件 {name} 的 status 是 ok 但没有 value"),
                "补上读数，或把 status 改成非 ok 并写明 unresolved",
            ));
        }
        if record.status != "ok" && record.value.is_some() {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_value_without_ok",
                &name,
                format!(
                    "证据文件 {name} 的 status 是 {} 却带了 value：缺失不许折叠成 ok",
                    record.status
                ),
                "去掉 value，把 status 改成非 ok 并写明 unresolved",
            ));
        }
        if record.status != "ok" && record.unresolved.is_empty() {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_missing_unresolved",
                &name,
                format!("证据文件 {name} 的 status 是 {} 但没有 unresolved", record.status),
                "写明还差什么：缺失必须显式写出",
            ));
        }
        if record.edge_kind == "comparison" && record.condition.reference.is_none() {
            evidence_digests_ok = false;
            violations.push(violation(
                "evidence_comparison_without_reference",
                &name,
                format!("证据文件 {name} 是 comparison 但没有 condition.reference"),
                "写明被比较对象的引用",
            ));
        }
    }
    for obligation in &ledger.obligations {
        for (key, refs) in &obligation.evidence_bindings {
            for reference in refs {
                if !known_refs.contains(reference) {
                    evidence_digests_ok = false;
                    violations.push(violation(
                        "evidence_missing",
                        &obligation.id,
                        format!(
                            "义务 {} 的 {} 绑定指向 {reference}，但磁盘上没有对应的证据文件",
                            obligation.id, key
                        ),
                        "重新提交这份证据，或修掉悬空的绑定",
                    ));
                }
            }
        }
        for reference in &obligation.verifier_refs {
            if !known_refs.contains(reference) {
                evidence_digests_ok = false;
                violations.push(violation(
                    "evidence_missing",
                    &obligation.id,
                    format!(
                        "义务 {} 的独立验证绑定指向 {reference}，但磁盘上没有对应的证据文件",
                        obligation.id
                    ),
                    "重新提交这份证据，或修掉悬空的绑定",
                ));
            }
        }
    }

    // ---------------------------------------------------------------- receipts
    let mut receipts: Vec<(String, HandcalcReceipt)> = Vec::new();
    for (name, path) in store::list_files(&dir.join("receipts"))? {
        let bytes = store::read_bytes(&path)?;
        match serde_json::from_slice::<HandcalcReceipt>(&bytes) {
            Ok(receipt) => receipts.push((name, receipt)),
            Err(error) => {
                receipt_chain_ok = false;
                violations.push(violation(
                    "receipt_unparsable",
                    &name,
                    format!("回执文件 {name} 无法按 atlas.handcalc_receipt/1 解析：{error}"),
                    "不要手改回执；重新走一遍对应动作",
                ));
            }
        }
    }
    receipts.sort_by_key(|(_, receipt)| receipt.seq);
    for (index, (name, receipt)) in receipts.iter().enumerate() {
        if receipt.seq != index as u64 {
            receipt_chain_ok = false;
            violations.push(violation(
                "receipt_seq_gap",
                name,
                format!(
                    "回执 {} 的 seq 是 {}，按顺序应该是 {index}：回执链断了",
                    name, receipt.seq
                ),
                "不要手改回执；重新走一遍对应动作",
            ));
        }
        if receipt.loop_id != manifest.id {
            receipt_chain_ok = false;
            violations.push(violation(
                "receipt_loop_mismatch",
                name,
                format!(
                    "回执 {name} 属于 loop {}，但当前 loop 是 {}",
                    receipt.loop_id, manifest.id
                ),
                "把别的 loop 的回执放回它自己的目录",
            ));
        }
        let expected_prev = if index == 0 {
            None
        } else {
            receipts[index - 1].1.digest.clone().into()
        };
        if receipt.prev_digest != expected_prev {
            receipt_chain_ok = false;
            violations.push(violation(
                "receipt_prev_digest_mismatch",
                name,
                format!(
                    "回执 {name} 的 prev_digest 是 {:?}，按链应该是 {:?}",
                    receipt.prev_digest, expected_prev
                ),
                "不要手改回执；重新走一遍对应动作",
            ));
        }
        let recomputed = receipt_digest(receipt);
        if recomputed != receipt.digest {
            receipt_chain_ok = false;
            violations.push(violation(
                "receipt_digest_mismatch",
                name,
                format!(
                    "回执 {name} 自称摘要 {}，复算得到 {recomputed}：回执被改过",
                    receipt.digest
                ),
                "不要手改回执；重新走一遍对应动作",
            ));
        }
    }
    let step_receipts = receipts
        .iter()
        .filter(|(_, receipt)| receipt.action == "step")
        .count() as u64;
    let revision_receipts = receipts
        .iter()
        .filter(|(_, receipt)| receipt.action == "revalidate")
        .count() as u64;

    // ------------------------------------------------------- atlas-check rules
    let ledger_value = serde_json::to_value(&ledger).unwrap_or(Value::Null);
    match run_rule("obligation_ledger", &ledger_value, RULE_LEDGER) {
        Some((true, _)) => {}
        Some((false, details)) => {
            ledger_rules_ok = false;
            for detail in details {
                violations.push(violation(
                    "obligation_ledger_inconsistent",
                    "ledger.json",
                    detail,
                    "按 atlas-check 的建议修义务台账",
                ));
            }
        }
        None => {
            ledger_rules_ok = false;
            violations.push(violation(
                "obligation_ledger_rule_missing",
                "ledger.json",
                format!("atlas-check 没有运行规则 {RULE_LEDGER}：不能当作通过"),
                "检查 atlas-check 的规则注册表",
            ));
        }
    }
    let report = atlas_process::obligation_gaps(&ledger);
    let report_value = serde_json::to_value(&report).unwrap_or(Value::Null);
    match run_rule("obligation_report", &report_value, RULE_REPORT) {
        Some((true, _)) => {}
        Some((false, details)) => {
            ledger_rules_ok = false;
            for detail in details {
                violations.push(violation(
                    "obligation_report_inconsistent",
                    "ledger.json",
                    detail,
                    "按 atlas-check 的建议修义务台账",
                ));
            }
        }
        None => {
            ledger_rules_ok = false;
            violations.push(violation(
                "obligation_report_rule_missing",
                "ledger.json",
                format!("atlas-check 没有运行规则 {RULE_REPORT}：不能当作通过"),
                "检查 atlas-check 的规则注册表",
            ));
        }
    }
    let session_value = serde_json::to_value(&session).unwrap_or(Value::Null);
    match run_rule("session", &session_value, RULE_SESSION) {
        Some((true, _)) => {}
        Some((false, details)) => {
            session_rules_ok = false;
            for detail in details {
                violations.push(violation(
                    "session_inconsistent",
                    "session.json",
                    detail,
                    "按 atlas-check 的建议修会话条目",
                ));
            }
        }
        None => {
            session_rules_ok = false;
            violations.push(violation(
                "session_rule_missing",
                "session.json",
                format!("atlas-check 没有运行规则 {RULE_SESSION}：不能当作通过"),
                "检查 atlas-check 的规则注册表",
            ));
        }
    }

    // ------------------------------------------------------------------ budget
    if manifest.budget.used_steps != step_receipts {
        budget_ok = false;
        violations.push(violation(
            "budget_used_steps_mismatch",
            "loop.budget.used_steps",
            format!(
                "loop.json 记的 used_steps 是 {}，回执里的 step 动作有 {step_receipts} 条",
                manifest.budget.used_steps
            ),
            "不要手改 loop.json；重新走一遍对应动作",
        ));
    }
    if manifest.budget.used_revisions != revision_receipts {
        budget_ok = false;
        violations.push(violation(
            "budget_used_revisions_mismatch",
            "loop.budget.used_revisions",
            format!(
                "loop.json 记的 used_revisions 是 {}，回执里的 revalidate 动作有 {revision_receipts} 条",
                manifest.budget.used_revisions
            ),
            "不要手改 loop.json；重新走一遍对应动作",
        ));
    }
    if manifest.budget.used_steps > manifest.budget.max_steps
        || manifest.budget.used_revisions > manifest.budget.max_revisions
    {
        budget_ok = false;
        violations.push(violation(
            "budget_overrun",
            "loop.budget",
            "预算用量超过上限：预算计数不自洽".to_string(),
            "不要手改 loop.json；重新走一遍对应动作",
        ));
    }
    if session.entries.len() as u64 != step_receipts {
        budget_ok = false;
        violations.push(violation(
            "session_entry_count_mismatch",
            "session.json",
            format!(
                "会话里有 {} 条条目，回执里的 step 动作有 {step_receipts} 条：每一步都要留一条条目",
                session.entries.len()
            ),
            "不要手改 session.json；重新走一遍对应动作",
        ));
    }

    // ------------------------------------------------- declared status vs truth
    let mut routes: BTreeMap<String, String> = BTreeMap::new();
    if let Some(map) = manifest
        .meta
        .get("atlas_routes")
        .and_then(|value| value.as_object())
    {
        for (authority, route) in map {
            if let Some(route) = route.as_str() {
                routes.insert(authority.clone(), route.to_string());
            }
        }
    }
    let context = EdgeContext {
        loop_id: manifest.id.clone(),
        statement: manifest.claim.statement.clone(),
        routes,
        budget_blocked: manifest.budget.used_steps >= manifest.budget.max_steps
            || manifest.budget.used_revisions >= manifest.budget.max_revisions,
    };
    let edges = derive_edges(&ledger, &context);
    let ledger_errors = atlas_process::ledger_errors(&ledger);
    let session_report = atlas_session::report_session(&session);
    let closable = edges.is_empty() && ledger_errors.is_empty() && session_report.status == "ok";
    if manifest.status == "closed" && !closable {
        ledger_rules_ok = false;
        violations.push(violation(
            "status_not_derived",
            "loop.status",
            format!(
                "loop.json 声明 closed，但独立复算得不到可闭合结论：剩余边 {} 条、会话报告状态 {}、台账问题 {} 条",
                edges.len(),
                session_report.status,
                ledger_errors.len()
            ),
            "补齐缺失边后重新 close；不要手改 loop.json",
        ));
    }
    if !crate::LOOP_STATUSES.contains(&manifest.status.as_str()) {
        ledger_rules_ok = false;
        violations.push(violation(
            "status_unknown",
            "loop.status",
            format!("loop.status 是 {}，不在允许的取值里", manifest.status),
            "用合法动作（step / narrow / close / revalidate）改变状态",
        ));
    }
    let session_bytes = store::read_bytes(&dir.join("session.json"))?;
    let expected_session_ref = format!("artifact:{}", store::digest_bytes(&session_bytes));
    if manifest.session_ref != expected_session_ref {
        session_rules_ok = false;
        violations.push(violation(
            "session_ref_stale",
            "loop.session_ref",
            format!(
                "loop.json 里的 session_ref 是 {}，但 session.json 的实际摘要是 {expected_session_ref}",
                manifest.session_ref
            ),
            "不要手改 loop.json；重新走一遍对应动作",
        ));
    }
    let ledger_bytes = store::read_bytes(&dir.join("ledger.json"))?;
    let expected_ledger_ref = format!("artifact:{}", store::digest_bytes(&ledger_bytes));
    if manifest.ledger_ref != expected_ledger_ref {
        ledger_rules_ok = false;
        violations.push(violation(
            "ledger_ref_stale",
            "loop.ledger_ref",
            format!(
                "loop.json 里的 ledger_ref 是 {}，但 ledger.json 的实际摘要是 {expected_ledger_ref}",
                manifest.ledger_ref
            ),
            "不要手改 loop.json；重新走一遍对应动作",
        ));
    }
    if let Some(head) = &manifest.receipts_head {
        let actual = receipts.last().map(|(_, receipt)| receipt.digest.clone());
        if actual.as_deref() != Some(head.as_str()) {
            receipt_chain_ok = false;
            violations.push(violation(
                "receipts_head_mismatch",
                "loop.receipts_head",
                format!(
                    "loop.json 里的 receipts_head 是 {head}，但链尾回执的摘要是 {:?}",
                    actual
                ),
                "不要手改 loop.json；重新走一遍对应动作",
            ));
        }
    }

    let status = if violations.is_empty() { "pass" } else { "fail" };
    Ok(HandcalcCheckReport {
        schema: SCHEMA_HANDCALC_CHECK_REPORT.into(),
        loop_id: manifest.id.clone(),
        status: status.into(),
        violations,
        recomputed: HandcalcRecomputed {
            receipt_chain_ok,
            evidence_digests_ok,
            ledger_rules_ok,
            session_rules_ok,
            budget_ok,
        },
    })
}

/// Digest of every field of a receipt except its own digest field.
fn receipt_digest(receipt: &HandcalcReceipt) -> String {
    let mut value = serde_json::to_value(receipt).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        map.remove("digest");
    }
    store::digest_value(&value)
}

/// Edge ids of the still-missing edges, for reporting.
pub fn pending_edge_ids(edges: &[crate::HandcalcEdge]) -> Vec<String> {
    edges.iter().map(edge_id).collect()
}
