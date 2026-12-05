//! 独立复算与查询：pending_edges / obligation_ids。
//!
//! `check`（独立复算）留在 crate 根，因为它与同名模块 `check` 并列，
//! 放在本模块里会让 `use crate::check;` 与函数名撞名。

use std::collections::BTreeSet;

use atlas_handcalc_contract::*;

use crate::edges::derive_edges;
use crate::store::HandcalcStore;

use super::loop_state::{edge_context, load_state};
/// Edge ids currently missing, in deterministic order.
pub fn pending_edges(
    store: &HandcalcStore,
    loop_id: &str,
) -> Result<Vec<HandcalcEdge>, HandcalcError> {
    let state = load_state(store, loop_id)?;
    Ok(derive_edges(&state.ledger, &edge_context(&state.manifest)))
}

/// Obligation ids declared in the ledger.
pub fn obligation_ids(
    store: &HandcalcStore,
    loop_id: &str,
) -> Result<BTreeSet<String>, HandcalcError> {
    let state = load_state(store, loop_id)?;
    Ok(state
        .ledger
        .obligations
        .iter()
        .map(|item| item.id.clone())
        .collect())
}
