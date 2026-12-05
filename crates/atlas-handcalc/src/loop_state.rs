//! loop 状态：装载一个 loop 的全部落盘事实，以及收据落盘与摘要。
//!
//! 这一层只读 `loop.json` / `session.json` / `ledger.json` / `receipts/`，
//! 不判定闭合、不替用户判断命题是否为真。

use std::collections::BTreeMap;
use std::path::Path;

use atlas_handcalc_contract::*;
use atlas_process::ObligationLedger;
use atlas_session::Session;
use serde_json::Value;

use crate::edges;
use crate::edges::{edge_id, EdgeContext};
use crate::store::{self, HandcalcStore};
/// Everything read from disk for one loop.
pub(super) struct LoopState {
    pub(super) manifest: HandcalcLoop,
    pub(super) session: Session,
    pub(super) ledger: ObligationLedger,
    pub(super) receipts: Vec<HandcalcReceipt>,
}

pub(super) fn edge_context(manifest: &HandcalcLoop) -> EdgeContext {
    let mut routes = BTreeMap::new();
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
    EdgeContext {
        loop_id: manifest.id.clone(),
        statement: manifest.claim.statement.clone(),
        routes,
        budget_blocked: manifest.budget.used_steps >= manifest.budget.max_steps
            || manifest.budget.used_revisions >= manifest.budget.max_revisions,
    }
}

pub(super) fn load_state(store: &HandcalcStore, loop_id: &str) -> Result<LoopState, HandcalcError> {
    let dir = store.loop_dir(loop_id)?;
    if !dir.exists() {
        return Err(HandcalcError::NotFound(format!("loop {loop_id} 不存在")));
    }
    let manifest: HandcalcLoop = store::read_json(&dir.join("loop.json"))?;
    let session: Session = store::read_json(&dir.join("session.json"))?;
    let ledger: ObligationLedger = store::read_json(&dir.join("ledger.json"))?;
    let mut receipts = Vec::new();
    for (_, path) in store::list_files(&dir.join("receipts"))? {
        let bytes = store::read_bytes(&path)?;
        let receipt: HandcalcReceipt = serde_json::from_slice(&bytes).map_err(|error| {
            HandcalcError::Invalid(format!(
                "回执文件 {} 无法解析：{error}",
                file_label(&path)
            ))
        })?;
        receipts.push(receipt);
    }
    receipts.sort_by_key(|receipt| receipt.seq);
    Ok(LoopState {
        manifest,
        session,
        ledger,
        receipts,
    })
}

pub(super) fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Keep declared status and computed effective status in sync.
pub(super) fn refresh_ledger(ledger: &mut ObligationLedger) {
    let effective = edges::effective_statuses(ledger);
    for obligation in &mut ledger.obligations {
        let status = effective.get(&obligation.id).cloned().unwrap_or_default();
        if status == "locally_closed" {
            if obligation.status == "open" {
                obligation.status = "locally_closed".into();
            }
        } else if obligation.status == "locally_closed" {
            obligation.status = "open".into();
        }
    }
}

pub(super) fn receipt_digest(receipt: &HandcalcReceipt) -> String {
    let mut value = serde_json::to_value(receipt).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        map.remove("digest");
    }
    store::digest_value(&value)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_receipt(
    loop_id: &str,
    seq: u64,
    action: &str,
    at: &str,
    prev_digest: Option<String>,
    inputs_digest: String,
    outputs_digest: String,
    edges_before: Vec<String>,
    edges_after: Vec<String>,
    status_after: String,
    note: Option<String>,
) -> HandcalcReceipt {
    let mut receipt = HandcalcReceipt {
        schema: SCHEMA_HANDCALC_RECEIPT.into(),
        loop_id: loop_id.to_string(),
        seq,
        action: action.to_string(),
        at: at.to_string(),
        prev_digest,
        inputs_digest,
        outputs_digest,
        edges_before,
        edges_after,
        status_after,
        note,
        digest: String::new(),
    };
    receipt.digest = receipt_digest(&receipt);
    receipt
}

pub(super) fn write_receipt(dir: &Path, receipt: &HandcalcReceipt) -> Result<(), HandcalcError> {
    let path = dir.join("receipts").join(format!("{}.json", receipt.seq));
    store::write_json(&path, receipt)?;
    Ok(())
}

pub(super) fn persist(
    dir: &Path,
    manifest: &mut HandcalcLoop,
    session: &Session,
    ledger: &ObligationLedger,
) -> Result<(), HandcalcError> {
    let session_digest = store::write_json(&dir.join("session.json"), session)?;
    let ledger_digest = store::write_json(&dir.join("ledger.json"), ledger)?;
    manifest.session_ref = format!("artifact:{session_digest}");
    manifest.ledger_ref = format!("artifact:{ledger_digest}");
    store::write_json(&dir.join("loop.json"), manifest)?;
    Ok(())
}

pub(super) fn state_digest(session: &Session, ledger: &ObligationLedger, manifest: &HandcalcLoop) -> String {
    let mut digest_manifest = manifest.clone();
    digest_manifest.receipts_head = None;
    store::digest_value(&serde_json::json!({
        "session": session,
        "ledger": ledger,
        "loop": digest_manifest,
    }))
}

pub(super) fn edge_ids(edges: &[HandcalcEdge]) -> Vec<String> {
    edges.iter().map(edge_id).collect()
}

pub(super) fn closable_now(state: &LoopState, edges: &[HandcalcEdge]) -> bool {
    edges.is_empty()
        && atlas_process::ledger_errors(&state.ledger).is_empty()
        && atlas_session::report_session(&state.session).status == "ok"
}

pub(super) fn result_of(
    manifest: &HandcalcLoop,
    edges: Vec<HandcalcEdge>,
    receipt: Option<HandcalcReceipt>,
    closable: bool,
) -> HandcalcResult {
    HandcalcResult {
        schema: SCHEMA_HANDCALC_RESULT.into(),
        loop_id: manifest.id.clone(),
        status: manifest.status.clone(),
        closable,
        edge: edges.first().cloned(),
        remaining: edges,
        receipt,
        revalidation: None,
        report: None,
        manifest: Some(manifest.clone()),
        session: None,
        ledger: None,
    }
}
