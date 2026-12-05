//! loop 生命周期：开启、查询下一条缺失边、查看与列举。
//!
//! `open` 建 loop 与台账；`next` 持续命名**下一条**缺失边（不一次倒出全部缺口）；
//! `show` / `list` 只读。

use std::fs;

use atlas_handcalc_contract::*;
use atlas_session::{ModelBinding, SessionBinding};
use serde_json::{Map, Value};

use crate::edges::derive_edges;
use crate::store::{self, HandcalcStore};

use super::loop_state::{
    build_receipt, closable_now, edge_context, edge_ids, load_state, persist, result_of,
    state_digest, write_receipt,
};
use super::obligation::build_ledger;
/// Open a new hand-calc loop.
///
/// When the caller declares no requirement at all, the ledger starts with one
/// obligation whose requirement set is empty — the first edge `next` names is
/// then the **declaration** edge, not an obligation Atlas invented.
pub fn open(
    store: &HandcalcStore,
    request: HandcalcOpenRequest,
) -> Result<HandcalcLoop, HandcalcError> {
    if request.schema != SCHEMA_HANDCALC_OPEN_REQUEST {
        return Err(HandcalcError::Usage(format!(
            "request.schema 必须是 {SCHEMA_HANDCALC_OPEN_REQUEST}"
        )));
    }
    if !store::is_safe_id(&request.id) {
        return Err(HandcalcError::Usage(format!(
            "loop id {} 只能含 ASCII 字母、数字、点、横线、下划线",
            request.id
        )));
    }
    if request.claim.subject_id.trim().is_empty()
        || request.claim.proposition_kind.trim().is_empty()
        || request.claim.statement.trim().is_empty()
    {
        return Err(HandcalcError::Usage(
            "claim 的 subject_id / proposition_kind / statement 都不能为空".into(),
        ));
    }
    if request.budget.max_steps == 0 {
        return Err(HandcalcError::Usage("budget.max_steps 必须至少为 1".into()));
    }
    if request.budget.used_steps != 0 || request.budget.used_revisions != 0 {
        return Err(HandcalcError::Usage("新建 loop 的预算用量必须是 0".into()));
    }
    let dir = store.loop_dir(&request.id)?;
    if dir.exists() {
        return Err(HandcalcError::Usage(format!(
            "loop {} 已存在，不能覆盖",
            request.id
        )));
    }
    let ledger = build_ledger(&request)?;
    let session = atlas_session::open_session(
        request.id.clone(),
        request.created_at.clone(),
        request.title.clone(),
        vec![SessionBinding {
            name: EXTERNAL_BINDING.to_string(),
            model: ModelBinding {
                model: "external".into(),
                revision: None,
                fingerprint: None,
                adapter: None,
            },
            view: None,
            condition: None,
            meta: Map::new(),
        }],
    );
    let mut meta = request.meta.clone();
    if !request.atlas_routes.is_empty() {
        meta.insert(
            "atlas_routes".into(),
            serde_json::to_value(&request.atlas_routes).unwrap_or(Value::Null),
        );
    }
    let mut manifest = HandcalcLoop {
        schema: SCHEMA_HANDCALC_LOOP.into(),
        id: request.id.clone(),
        created_at: request.created_at.clone(),
        title: request.title.clone(),
        claim: request.claim.clone(),
        budget: HandcalcBudget {
            max_steps: request.budget.max_steps,
            max_revisions: request.budget.max_revisions,
            used_steps: 0,
            used_revisions: 0,
        },
        status: "open".into(),
        session_ref: String::new(),
        ledger_ref: String::new(),
        revisions: Vec::new(),
        receipts_head: None,
        meta,
    };
    fs::create_dir_all(dir.join("evidence"))?;
    fs::create_dir_all(dir.join("receipts"))?;
    let edges = derive_edges(&ledger, &edge_context(&manifest));
    let receipt = build_receipt(
        &manifest.id,
        0,
        "open",
        &store::now_timestamp()?,
        None,
        store::digest_value(&request),
        state_digest(&session, &ledger, &manifest),
        Vec::new(),
        edge_ids(&edges),
        manifest.status.clone(),
        None,
    );
    write_receipt(&dir, &receipt)?;
    manifest.receipts_head = Some(receipt.digest.clone());
    persist(&dir, &mut manifest, &session, &ledger)?;
    Ok(manifest)
}

/// Name the next missing edge.
///
/// Deterministic: the same state always yields the same edge.
pub fn next(store: &HandcalcStore, loop_id: &str) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, loop_id)?;
    let edges = derive_edges(&state.ledger, &edge_context(&state.manifest));
    let closable = closable_now(&state, &edges);
    Ok(result_of(&state.manifest, edges, None, closable))
}

/// Show the loop manifest, its session and its ledger.
pub fn show(store: &HandcalcStore, loop_id: &str) -> Result<HandcalcResult, HandcalcError> {
    let state = load_state(store, loop_id)?;
    let edges = derive_edges(&state.ledger, &edge_context(&state.manifest));
    let closable = closable_now(&state, &edges);
    let mut result = result_of(&state.manifest, edges, None, closable);
    result.session = Some(state.session);
    result.ledger = Some(state.ledger);
    Ok(result)
}

/// List every loop under the work root.
pub fn list(store: &HandcalcStore) -> Result<Vec<HandcalcLoop>, HandcalcError> {
    let mut out = Vec::new();
    for id in store.loop_ids()? {
        let dir = store.loop_dir(&id)?;
        let manifest: HandcalcLoop = store::read_json(&dir.join("loop.json"))?;
        if manifest.id != id {
            return Err(HandcalcError::Invalid(format!(
                "loop 目录「{id}」里的 loop.json 声明的 id 是「{}」：目录名与 loop id 不一致，先查清这个目录的来历",
                manifest.id
            )));
        }
        out.push(manifest);
    }
    Ok(out)
}
