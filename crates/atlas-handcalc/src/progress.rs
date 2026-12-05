//! loop 推进：step / revalidate / close / narrow。
//!
//! `step` 只接受**当前边**的证据；`revalidate` 在绑定变更后把受影响的边重新打开
//!（绝不静默保留 ok）；`close` 只在可局部闭合时闭合；`narrow` 收窄义务范围。

use std::collections::BTreeMap;
use std::fs;

use atlas_handcalc_contract::*;
use atlas_session::SessionEntry;
use serde_json::{Map, Value};

use crate::edges::{derive_edges, edge_id};
use crate::store::{self, HandcalcStore};

use super::loop_state::{
    build_receipt, edge_context, edge_ids, load_state, persist, refresh_ledger, result_of,
    state_digest, write_receipt, LoopState,
};
use super::obligation::{next_status, parse_declaration, validate_evidence};
/// Accept one piece of evidence for the **current** edge and advance the loop.
///
/// A mismatch is rejected before anything is written: no evidence file, no
/// session entry, no ledger change, no receipt.
pub fn step(
    store: &HandcalcStore,
    request: HandcalcRequest,
) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, &request.loop_id)?;
    let evidence = request
        .evidence
        .clone()
        .ok_or_else(|| HandcalcError::Usage("step 必须带一份证据".into()))?;
    validate_evidence(&evidence, &request.loop_id)?;
    if state.manifest.status == "closed" {
        return Err(HandcalcError::Usage(
            "loop 已闭合：不能再追加证据（要改结论请开新 loop）".into(),
        ));
    }
    if state.manifest.status == "abandoned" {
        return Err(HandcalcError::Usage("loop 已放弃：不能再追加证据".into()));
    }
    if state.manifest.budget.used_steps >= state.manifest.budget.max_steps {
        return Err(HandcalcError::Usage(format!(
            "预算已耗尽：used_steps={} 不小于 max_steps={}",
            state.manifest.budget.used_steps, state.manifest.budget.max_steps
        )));
    }
    let dir = store.loop_dir(&request.loop_id)?;
    let edges = derive_edges(&state.ledger, &edge_context(&state.manifest));
    let edge = edges.first().cloned().ok_or_else(|| {
        HandcalcError::Usage("没有待补的边：先看 handcalc next".into())
    })?;
    if let Some(blocker) = &edge.blocked_by {
        return Err(HandcalcError::Usage(format!(
            "当前边 {} 被阻塞（blocked_by={}）：手算关不掉它",
            edge_id(&edge),
            blocker
        )));
    }
    if evidence.obligation_id != edge.obligation_id
        || evidence.key != edge.key
        || evidence.edge_kind != edge.kind
        || evidence.schema != edge.accepted_schema
    {
        return Err(HandcalcError::Usage(format!(
            "证据与当前边不匹配：当前边是 {}（obligation_id={}、key={}、accepted_schema={}），收到的是 {}:{}:{}（schema={}）",
            edge_id(&edge),
            edge.obligation_id,
            edge.key,
            edge.accepted_schema,
            evidence.obligation_id,
            evidence.edge_kind,
            evidence.key,
            evidence.schema,
        )));
    }

    // The evidence file is named by the digest of its own bytes.
    let evidence_bytes = store::canonical_json(&evidence).into_bytes();
    let digest = store::digest_bytes(&evidence_bytes);
    let reference = digest.clone();
    let evidence_path = dir
        .join("evidence")
        .join(format!("{}.json", digest.trim_start_matches("sha256:")));
    fs::write(&evidence_path, &evidence_bytes)?;

    let mut ledger = state.ledger.clone();
    {
        let obligation = ledger
            .obligations
            .iter_mut()
            .find(|item| item.id == edge.obligation_id)
            .ok_or_else(|| {
                HandcalcError::Usage(format!("台账里没有义务 {}", edge.obligation_id))
            })?;
        match edge.kind.as_str() {
            "declaration" => {
                let value = evidence
                    .value
                    .as_ref()
                    .ok_or_else(|| HandcalcError::Usage("声明证据必须带 value".into()))?;
                let declared = parse_declaration(value)?;
                obligation.required_evidence = declared.to_required();
            }
            "observation" | "comparison" | "counterfactual" | "negative_cases" => {
                obligation
                    .evidence_bindings
                    .entry(edge.key.clone())
                    .or_default()
                    .push(reference.clone());
            }
            "independent_verifier" => {
                obligation.verifier_refs.push(reference.clone());
            }
            "unresolved" => {
                obligation.unresolved.retain(|item| item != &edge.key);
            }
            "unavailable_authority" => {
                obligation
                    .unavailable_authority
                    .retain(|item| item != &edge.key);
            }
            "dependency" => {
                return Err(HandcalcError::Usage(
                    "依赖边不是手算能补的：先修台账里的依赖声明".into(),
                ));
            }
            other => {
                return Err(HandcalcError::Usage(format!("未知的边类型 {other}")));
            }
        }
    }
    refresh_ledger(&mut ledger);

    let mut session = state.session.clone();
    let entry = SessionEntry {
        seq: session.entries.len() as u64,
        question: format!("[{}] {}", edge.kind, edge.key),
        operation: "handcalc.step".into(),
        inputs: BTreeMap::from([
            (
                "producer_binding".to_string(),
                format!("binding:{EXTERNAL_BINDING}"),
            ),
            ("obligation_id".to_string(), edge.obligation_id.clone()),
            ("edge_kind".to_string(), edge.kind.clone()),
            ("key".to_string(), edge.key.clone()),
        ]),
        result_ref: if evidence.status == "ok" {
            Some(reference.clone())
        } else {
            None
        },
        status: evidence.status.clone(),
        evidence: vec![reference.clone()],
        unresolved: evidence.unresolved.clone(),
        meta: Map::new(),
    };
    atlas_session::append_entry(&mut session, entry)
        .map_err(|errors| HandcalcError::Invalid(format!("会话条目不合法：{}", errors.join("；"))))?;

    let mut manifest = state.manifest.clone();
    manifest.budget.used_steps += 1;
    let edges_after = derive_edges(&ledger, &edge_context(&manifest));
    manifest.status = next_status(&manifest, &edges_after);
    let receipt = build_receipt(
        &manifest.id,
        state.receipts.len() as u64,
        "step",
        &store::now_timestamp()?,
        state
            .manifest
            .receipts_head
            .clone()
            .or_else(|| state.receipts.last().map(|receipt| receipt.digest.clone())),
        store::digest_value(&evidence),
        state_digest(&session, &ledger, &manifest),
        edge_ids(&edges),
        edge_ids(&edges_after),
        manifest.status.clone(),
        None,
    );
    write_receipt(&dir, &receipt)?;
    manifest.receipts_head = Some(receipt.digest.clone());
    persist(&dir, &mut manifest, &session, &ledger)?;
    let closable = edges_after.is_empty()
        && atlas_process::ledger_errors(&ledger).is_empty()
        && atlas_session::report_session(&session).status == "ok";
    let mut result = result_of(&manifest, edges_after, Some(receipt), closable);
    result.session = Some(session);
    result.ledger = Some(ledger);
    Ok(result)
}

/// Reopen the edges that a binding change invalidated.
///
/// The verdict comes from `atlas_session::revalidate_session`. Affected
/// entries are downgraded to `missing`, their evidence bindings are dropped
/// from the ledger, and the loop goes back to `open` — an `ok` entry is
/// never silently kept.
pub fn revalidate(
    store: &HandcalcStore,
    request: HandcalcRequest,
) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, &request.loop_id)?;
    let binding = request
        .binding
        .clone()
        .ok_or_else(|| HandcalcError::Usage("revalidate 必须指明变更的 binding".into()))?;
    let to = request
        .to
        .clone()
        .ok_or_else(|| HandcalcError::Usage("revalidate 必须给出新的模型身份".into()))?;
    let verdict = atlas_session::revalidate_session(&state.session, &binding, to.clone())
        .map_err(|errors| HandcalcError::Usage(format!("无法重验：{}", errors.join("；"))))?;
    let dir = store.loop_dir(&request.loop_id)?;

    let mut session = state.session.clone();
    let mut degraded: Vec<u64> = Vec::new();
    if verdict.status == "must_remeasure" {
        degraded = verdict.affected_entries.clone();
    } else if verdict.status == "undetermined" {
        // Nothing can be proven independent of the changed binding.
        degraded = session.entries.iter().map(|entry| entry.seq).collect();
    }
    let mut stale_refs: Vec<String> = Vec::new();
    for seq in &degraded {
        if let Some(entry) = session.entries.iter_mut().find(|item| item.seq == *seq) {
            stale_refs.extend(entry.evidence.iter().cloned());
            entry.status = "missing".into();
            entry.result_ref = None;
            entry.unresolved = vec![format!("binding {binding} 变更，需重测")];
        }
    }
    let mut ledger = state.ledger.clone();
    if !stale_refs.is_empty() {
        for obligation in &mut ledger.obligations {
            for values in obligation.evidence_bindings.values_mut() {
                values.retain(|value| !stale_refs.contains(value));
            }
            obligation.evidence_bindings.retain(|_, values| !values.is_empty());
            obligation.verifier_refs.retain(|value| !stale_refs.contains(value));
        }
        refresh_ledger(&mut ledger);
    }

    let mut manifest = state.manifest.clone();
    manifest.budget.used_revisions += 1;
    let at = store::now_timestamp()?;
    manifest.revisions.push(HandcalcRevision {
        from: store::canonical_json(&verdict.from),
        to: store::canonical_json(&verdict.to),
        reason: verdict.reason.clone(),
        at: at.clone(),
    });
    session.revisions.push(atlas_session::SessionRevision {
        from: store::canonical_json(&verdict.from),
        to: store::canonical_json(&verdict.to),
        reason: verdict.reason.clone(),
        at,
    });
    let edges_before = derive_edges(&state.ledger, &edge_context(&state.manifest));
    let edges_after = derive_edges(&ledger, &edge_context(&manifest));
    if manifest.status != "closed" && manifest.status != "abandoned" {
        manifest.status = next_status(&manifest, &edges_after);
    }
    let receipt = build_receipt(
        &manifest.id,
        state.receipts.len() as u64,
        "revalidate",
        &store::now_timestamp()?,
        state
            .manifest
            .receipts_head
            .clone()
            .or_else(|| state.receipts.last().map(|receipt| receipt.digest.clone())),
        store::digest_value(&serde_json::json!({
            "binding": binding,
            "to": to,
        })),
        state_digest(&session, &ledger, &manifest),
        edge_ids(&edges_before),
        edge_ids(&edges_after),
        manifest.status.clone(),
        Some(verdict.reason.clone()),
    );
    write_receipt(&dir, &receipt)?;
    manifest.receipts_head = Some(receipt.digest.clone());
    persist(&dir, &mut manifest, &session, &ledger)?;
    let closable = edges_after.is_empty()
        && atlas_process::ledger_errors(&ledger).is_empty()
        && atlas_session::report_session(&session).status == "ok";
    let mut result = result_of(&manifest, edges_after, Some(receipt), closable);
    result.revalidation = Some(verdict);
    result.session = Some(session);
    result.ledger = Some(ledger);
    Ok(result)
}

/// Close the loop — only on a **local** closure.
///
/// The closure receipt states that the closure is local: relative to the
/// declared evidence, not a judgement that the claim is true.
pub fn close(
    store: &HandcalcStore,
    request: HandcalcRequest,
) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, &request.loop_id)?;
    let edges = derive_edges(&state.ledger, &edge_context(&state.manifest));
    let problems = close_problems(&state, &edges);
    if !problems.is_empty() {
        return Err(HandcalcError::CloseRejected {
            message: format!("close 被拒：{}", problems.join("；")),
            remaining: edges,
        });
    }
    let dir = store.loop_dir(&request.loop_id)?;
    let mut manifest = state.manifest.clone();
    manifest.status = "closed".into();
    manifest
        .meta
        .insert("closure_note".into(), Value::String(LOCAL_CLOSURE_NOTE.into()));
    let receipt = build_receipt(
        &manifest.id,
        state.receipts.len() as u64,
        "close",
        &store::now_timestamp()?,
        state
            .manifest
            .receipts_head
            .clone()
            .or_else(|| state.receipts.last().map(|receipt| receipt.digest.clone())),
        store::digest_value(&serde_json::json!({ "loop_id": request.loop_id })),
        state_digest(&state.session, &state.ledger, &manifest),
        edge_ids(&edges),
        Vec::new(),
        manifest.status.clone(),
        Some(LOCAL_CLOSURE_NOTE.into()),
    );
    write_receipt(&dir, &receipt)?;
    manifest.receipts_head = Some(receipt.digest.clone());
    persist(&dir, &mut manifest, &state.session, &state.ledger)?;
    let mut result = result_of(&manifest, Vec::new(), Some(receipt), true);
    result.session = Some(state.session);
    result.ledger = Some(state.ledger);
    Ok(result)
}

pub(super) fn close_problems(state: &LoopState, edges: &[HandcalcEdge]) -> Vec<String> {
    let mut problems = Vec::new();
    if !edges.is_empty() {
        problems.push(format!("还有 {} 条缺失边未补齐", edges.len()));
    }
    let ledger_errors = atlas_process::ledger_errors(&state.ledger);
    if !ledger_errors.is_empty() {
        problems.push(format!("义务台账不一致：{}", ledger_errors.join("；")));
    }
    let report = atlas_session::report_session(&state.session);
    if report.status != "ok" {
        problems.push(format!("会话报告状态是 {}（ok 才算闭合）", report.status));
    }
    let session_errors = atlas_session::session_violations(&state.session);
    if !session_errors.is_empty() {
        problems.push(format!("会话不自洽：{}", session_errors.join("；")));
    }
    if state.manifest.budget.used_steps > state.manifest.budget.max_steps
        || state.manifest.budget.used_revisions > state.manifest.budget.max_revisions
    {
        problems.push("预算计数不自洽".into());
    }
    problems
}

/// Narrow the loop: record that the claim was narrowed, keep the rest open.
///
/// Narrowing never turns a loop into a closed one.
pub fn narrow(
    store: &HandcalcStore,
    request: HandcalcRequest,
) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, &request.loop_id)?;
    let reason = request
        .reason
        .clone()
        .ok_or_else(|| HandcalcError::Usage("narrow 必须给理由".into()))?;
    if reason.trim().is_empty() {
        return Err(HandcalcError::Usage("narrow 的理由不能为空".into()));
    }
    if state.manifest.status == "closed" {
        return Err(HandcalcError::Usage(
            "已闭合的 loop 不能 narrow：要改范围请开新 loop".into(),
        ));
    }
    let dir = store.loop_dir(&request.loop_id)?;
    let mut manifest = state.manifest.clone();
    manifest.status = "narrowed".into();
    manifest
        .meta
        .insert("narrow_reason".into(), Value::String(reason.clone()));
    let edges = derive_edges(&state.ledger, &edge_context(&manifest));
    let receipt = build_receipt(
        &manifest.id,
        state.receipts.len() as u64,
        "narrow",
        &store::now_timestamp()?,
        state
            .manifest
            .receipts_head
            .clone()
            .or_else(|| state.receipts.last().map(|receipt| receipt.digest.clone())),
        store::digest_value(&serde_json::json!({ "reason": reason })),
        state_digest(&state.session, &state.ledger, &manifest),
        edge_ids(&edges),
        edge_ids(&edges),
        manifest.status.clone(),
        Some(reason),
    );
    write_receipt(&dir, &receipt)?;
    manifest.receipts_head = Some(receipt.digest.clone());
    persist(&dir, &mut manifest, &state.session, &state.ledger)?;
    let closable = edges.is_empty()
        && atlas_process::ledger_errors(&state.ledger).is_empty()
        && atlas_session::report_session(&state.session).status == "ok";
    let mut result = result_of(&manifest, edges, Some(receipt), closable);
    result.session = Some(state.session);
    result.ledger = Some(state.ledger);
    Ok(result)
}
