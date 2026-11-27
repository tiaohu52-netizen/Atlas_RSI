//! Model views and explicit sessions.
//!
//! A session is a manifest of model bindings, structured entries, evidence
//! references and unresolved variables. It never runs a model and never stores
//! hidden chat memory: continuity comes from explicit bindings and evidence.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod measurement;
pub mod schema;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Model view contract id.
pub const SCHEMA_MODEL_VIEW: &str = "atlas.model_view/1";
/// Session contract id.
pub const SCHEMA_SESSION: &str = "atlas.session/1";
/// Session report contract id.
pub const SCHEMA_SESSION_REPORT: &str = "atlas.session_report/1";
/// Session revalidation contract id.
pub const SCHEMA_SESSION_REVALIDATION: &str = "atlas.session_revalidation/1";
/// Session open request contract id.
pub const SCHEMA_SESSION_OPEN_REQUEST: &str = "atlas.session_open_request/1";
/// Session append request contract id.
pub const SCHEMA_SESSION_APPEND_REQUEST: &str = "atlas.session_append_request/1";
/// Session revalidation request contract id.
pub const SCHEMA_SESSION_REVALIDATE_REQUEST: &str = "atlas.session_revalidate_request/1";

/// Entry statuses. `ok` is the only status that must carry a result reference.
pub const ENTRY_STATUSES: [&str; 5] = ["ok", "undetermined", "needs_backend", "missing", "error"];

/// A model identity bound into a view or session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelBinding {
    /// Model spec or id.
    pub model: String,
    /// Optional immutable revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Content fingerprint, when the producer has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    /// Adapter name, when relevant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
}

/// One model view: a declared way to answer questions about a model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelView {
    /// Schema id.
    pub schema: String,
    /// Stable view id.
    pub id: String,
    /// Bound model.
    pub model: ModelBinding,
    /// View kind (`behavior`, `structure`, `process`, `gradient`, `trajectory`, `proxy`, ...).
    pub kind: String,
    /// Operation that produces this view.
    pub producer: String,
    /// Input schemas accepted by the producer.
    #[serde(default)]
    pub input_schemas: Vec<String>,
    /// Evidence schemas emitted by the view.
    #[serde(default)]
    pub evidence_schemas: Vec<String>,
    /// Availability (`ready`, `needs_backend`, `unavailable`, ...).
    pub availability: String,
    /// Explicit domain limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A named model/view binding inside a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionBinding {
    /// Binding name used by entries.
    pub name: String,
    /// Bound model.
    pub model: ModelBinding,
    /// Optional view id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    /// Optional condition/context label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One explicit question/result entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionEntry {
    /// Monotonic sequence number starting at 0.
    pub seq: u64,
    /// The question, as a stable textual label (not a hidden chat turn).
    pub question: String,
    /// Operation used to answer it.
    pub operation: String,
    /// Named input references (`binding:<name>`, `artifact:sha256:...`, ...).
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Result artifact reference, required for `ok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<String>,
    /// One of [`ENTRY_STATUSES`].
    pub status: String,
    /// Evidence references consumed or produced.
    #[serde(default)]
    pub evidence: Vec<String>,
    /// Explicit unresolved variables.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A revision link between session states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionRevision {
    /// Previous session artifact reference.
    pub from: String,
    /// New session artifact reference.
    pub to: String,
    /// Why the revision happened.
    pub reason: String,
    /// When it happened (ISO-8601 or opaque stable timestamp).
    pub at: String,
}

/// A session manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Session {
    /// Schema id.
    pub schema: String,
    /// Stable session id.
    pub id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Optional human title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Named model/view bindings.
    #[serde(default)]
    pub bindings: Vec<SessionBinding>,
    /// Entries in sequence order.
    #[serde(default)]
    pub entries: Vec<SessionEntry>,
    /// Revision links.
    #[serde(default)]
    pub revisions: Vec<SessionRevision>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A derived session report (no new measurement).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionReport {
    /// Schema id.
    pub schema: String,
    /// Session id.
    pub session: String,
    /// `empty` / `ok` / `partial`.
    pub status: String,
    /// Number of entries.
    pub n_entries: u64,
    /// Union of unresolved variables.
    pub unresolved: Vec<String>,
    /// Union of evidence references.
    pub evidence: Vec<String>,
    /// Entry summaries in sequence order.
    pub entries: Vec<SessionEntrySummary>,
}

/// One entry summary in a report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionEntrySummary {
    /// Entry sequence.
    pub seq: u64,
    /// Operation.
    pub operation: String,
    /// Status.
    pub status: String,
    /// Result reference, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<String>,
}

/// Structural validation for a model view.
pub fn model_view_violations(view: &ModelView) -> Vec<String> {
    let mut errors = Vec::new();
    if view.schema != SCHEMA_MODEL_VIEW {
        errors.push(format!(
            "schema 必须是 {SCHEMA_MODEL_VIEW}，得到 {}",
            view.schema
        ));
    }
    if view.id.trim().is_empty() {
        errors.push("view.id 不能为空".into());
    }
    if view.model.model.trim().is_empty() {
        errors.push("view.model.model 不能为空".into());
    }
    if view.kind.trim().is_empty() || view.producer.trim().is_empty() {
        errors.push("view.kind / view.producer 不能为空".into());
    }
    if view.availability.trim().is_empty() {
        errors.push("view.availability 不能为空".into());
    }
    if model_binding_changed_core(&view.model) {
        errors.push("view.model 的 revision/fingerprint 至少要有一种稳定身份".into());
    }
    errors
}

fn model_binding_changed_core(binding: &ModelBinding) -> bool {
    binding.revision.is_none() && binding.fingerprint.is_none()
}

/// Structural validation for a session.
pub fn session_violations(session: &Session) -> Vec<String> {
    let mut errors = Vec::new();
    if session.schema != SCHEMA_SESSION {
        errors.push(format!(
            "schema 必须是 {SCHEMA_SESSION}，得到 {}",
            session.schema
        ));
    }
    if session.id.trim().is_empty() || session.created_at.trim().is_empty() {
        errors.push("session.id / created_at 不能为空".into());
    }
    let mut names = BTreeSet::new();
    for binding in &session.bindings {
        if binding.name.trim().is_empty() {
            errors.push("binding.name 不能为空".into());
        } else if !names.insert(binding.name.as_str()) {
            errors.push(format!("binding `{}` 重复", binding.name));
        }
        if binding.model.model.trim().is_empty() {
            errors.push(format!("binding `{}` 的 model 为空", binding.name));
        }
    }
    let mut seqs = BTreeSet::new();
    for (index, entry) in session.entries.iter().enumerate() {
        if entry.seq != index as u64 {
            errors.push(format!(
                "entry seq 必须从 0 连续递增：位置 {index} 是 {}",
                entry.seq
            ));
        }
        if !seqs.insert(entry.seq) {
            errors.push(format!("entry seq {} 重复", entry.seq));
        }
        if entry.question.trim().is_empty() || entry.operation.trim().is_empty() {
            errors.push(format!("entry {} 的 question/operation 不能为空", entry.seq));
        }
        if !ENTRY_STATUSES.contains(&entry.status.as_str()) {
            errors.push(format!(
                "entry {} 的 status `{}` 不在 {:?}",
                entry.seq, entry.status, ENTRY_STATUSES
            ));
        }
        if entry.status == "ok" && entry.result_ref.is_none() {
            errors.push(format!("entry {} 是 ok 但没有 result_ref", entry.seq));
        }
        if entry.status != "ok" && entry.unresolved.is_empty() {
            errors.push(format!(
                "entry {} 是 {} 但没有 unresolved；缺失必须显式写出",
                entry.seq, entry.status
            ));
        }
    }
    errors
}

/// Create an empty session with explicit bindings.
pub fn open_session(
    id: impl Into<String>,
    created_at: impl Into<String>,
    title: Option<String>,
    bindings: Vec<SessionBinding>,
) -> Session {
    Session {
        schema: SCHEMA_SESSION.into(),
        id: id.into(),
        created_at: created_at.into(),
        title,
        bindings,
        entries: Vec::new(),
        revisions: Vec::new(),
        meta: Map::new(),
    }
}

/// Append one entry; the caller supplies the next sequence explicitly.
pub fn append_entry(session: &mut Session, entry: SessionEntry) -> Result<(), Vec<String>> {
    let expected = session.entries.len() as u64;
    if entry.seq != expected {
        return Err(vec![format!(
            "下一条 entry seq 必须是 {expected}，得到 {}",
            entry.seq
        )]);
    }
    session.entries.push(entry);
    let errors = session_violations(session);
    if !errors.is_empty() {
        session.entries.pop();
        return Err(errors);
    }
    Ok(())
}

/// Derive a report from a session. This is a pure projection, not a measurement.
pub fn report_session(session: &Session) -> SessionReport {
    let mut unresolved = BTreeSet::new();
    let mut evidence = BTreeSet::new();
    let mut entries = Vec::new();
    let mut all_ok = true;
    for entry in &session.entries {
        unresolved.extend(entry.unresolved.iter().cloned());
        evidence.extend(entry.evidence.iter().cloned());
        if entry.status != "ok" {
            all_ok = false;
        }
        entries.push(SessionEntrySummary {
            seq: entry.seq,
            operation: entry.operation.clone(),
            status: entry.status.clone(),
            result_ref: entry.result_ref.clone(),
        });
    }
    let status = if session.entries.is_empty() {
        "empty"
    } else if all_ok {
        "ok"
    } else {
        "partial"
    };
    SessionReport {
        schema: SCHEMA_SESSION_REPORT.into(),
        session: session.id.clone(),
        status: status.into(),
        n_entries: session.entries.len() as u64,
        unresolved: unresolved.into_iter().collect(),
        evidence: evidence.into_iter().collect(),
        entries,
    }
}

/// Result of revalidating a session after one binding changed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionRevalidation {
    /// Schema id.
    pub schema: String,
    /// Session id.
    pub session: String,
    /// Binding name whose model changed.
    pub binding: String,
    /// Previous model identity.
    pub from: ModelBinding,
    /// New model identity.
    pub to: ModelBinding,
    /// `unaffected` / `must_remeasure` / `undetermined`.
    pub status: String,
    /// Entries whose evidence depends on the binding.
    #[serde(default)]
    pub affected_entries: Vec<u64>,
    /// Why the status was chosen.
    pub reason: String,
}

/// Conservatively revalidate a session after replacing one binding.
///
/// An entry depends on a binding only when it explicitly names
/// `binding:<name>` in its inputs or evidence. Entries without an explicit
/// dependency cannot be proven unaffected: if the binding actually changed and
/// some entries exist without references, the result is `undetermined`, never
/// `unaffected`.
pub fn revalidate_session(
    session: &Session,
    binding: &str,
    to: ModelBinding,
) -> Result<SessionRevalidation, Vec<String>> {
    let mut errors = session_violations(session);
    let Some(existing) = session.bindings.iter().find(|item| item.name == binding) else {
        errors.push(format!("binding `{binding}` 不在会话里"));
        return Err(errors);
    };
    if !errors.is_empty() {
        return Err(errors);
    }
    let from = existing.model.clone();
    let same = from == to;
    let marker = format!("binding:{binding}");
    let mut affected = Vec::new();
    let mut unreferenced = Vec::new();
    for entry in &session.entries {
        let references = entry.inputs.values().any(|value| value == &marker || value.contains(&marker))
            || entry.evidence.iter().any(|value| value == &marker || value.contains(&marker));
        if references {
            affected.push(entry.seq);
        } else {
            unreferenced.push(entry.seq);
        }
    }
    let (status, reason) = if same {
        ("unaffected".to_string(), "binding identity is unchanged".to_string())
    } else if affected.is_empty() && unreferenced.is_empty() {
        ("unaffected".to_string(), "session has no entries".to_string())
    } else if affected.is_empty() {
        (
            "undetermined".to_string(),
            format!(
                "binding changed but entries {:?} do not name the dependency; cannot prove independence",
                unreferenced
            ),
        )
    } else if unreferenced.is_empty() {
        (
            "must_remeasure".to_string(),
            format!("entries {:?} explicitly depend on `{binding}`", affected),
        )
    } else {
        (
            "must_remeasure".to_string(),
            format!(
                "entries {:?} depend on `{binding}`; entries {:?} have no explicit dependency and are also not proven unaffected",
                affected, unreferenced
            ),
        )
    };
    Ok(SessionRevalidation {
        schema: SCHEMA_SESSION_REVALIDATION.into(),
        session: session.id.clone(),
        binding: binding.to_string(),
        from,
        to,
        status,
        affected_entries: if same { Vec::new() } else { affected },
        reason,
    })
}


/// Request to open a session through the component route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionOpenRequest {
    /// Schema id.
    pub schema: String,
    /// Session id.
    pub id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Optional title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Initial bindings.
    #[serde(default)]
    pub bindings: Vec<SessionBinding>,
}

/// Request to revalidate one binding through the component route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionRevalidateRequest {
    /// Schema id.
    pub schema: String,
    /// Session to revalidate.
    pub session: Session,
    /// Binding name whose model changed.
    pub binding: String,
    /// Replacement model identity.
    pub to: ModelBinding,
}

/// Request to append one entry through the component route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SessionAppendRequest {
    /// Schema id.
    pub schema: String,
    /// Session to append to.
    pub session: Session,
    /// Entry; its `seq` must equal the current entry count.
    pub entry: SessionEntry,
}


#[cfg(test)]
mod tests;
