//! The host records only measured candidate results and acknowledged model writes.

use super::LiveCall;
use atlas_core::cooperative_edit::{
    CaseSplit, CooperativeStudy, RegionReceipt, SCHEMA_COOPERATIVE_EDIT_REPORT,
};
use serde_json::Value;

pub(super) fn is_proposal_id(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|digest| {
        digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

pub(super) fn valid_cooperation(state: &Value, study: &CooperativeStudy) -> bool {
    let report = &state["cooperation"];
    let provenance = &report["provenance"];
    if report["schema"] != SCHEMA_COOPERATIVE_EDIT_REPORT
        || report["study_id"].as_str() != Some(&study.id)
        || !atlas_check::resident_boundary::matches_trial(state, report)
        || provenance["source"].as_str() != Some(study.source.as_str())
        || serde_json::to_value(study).ok().as_ref() != report.get("study")
    {
        return false;
    }
    for (field, limit) in [
        ("forwards", study.budget.max_forwards),
        ("backwards", study.budget.max_backwards),
        ("candidates", study.budget.max_candidates),
        ("editable_elements", study.budget.max_elements),
    ] {
        if !report["counters"][field]
            .as_u64()
            .is_some_and(|count| count <= limit as u64)
        {
            return false;
        }
    }
    let Some(rows) = report["validation"]["candidates"].as_array() else {
        return false;
    };
    if report["counters"]["candidates"].as_u64() != Some(rows.len() as u64) {
        return false;
    }
    let mut ids = std::collections::BTreeSet::new();
    if !rows.iter().all(|row| {
        row["id"]
            .as_str()
            .is_some_and(|id| !id.is_empty() && ids.insert(id))
            && row["eligible"].is_boolean()
            && [
                "gain",
                "global_regression",
                "worst_group_regression",
                "worst_retention",
            ]
            .iter()
            .all(|&key| row[key].as_f64().is_some_and(f64::is_finite))
    }) {
        return false;
    }
    match report["status"].as_str() {
        Some("rejected") => {
            report.get("proposal") == Some(&Value::Null)
                && report.get("selected") == Some(&Value::Null)
        }
        Some("eligible") => {
            let Some(selected) = report["selected"].as_str() else {
                return false;
            };
            let selection = report
                .get("intersection_selection")
                .filter(|v| !v.is_null())
                .unwrap_or(&report["validation"]);
            let audit_requested = study
                .cases
                .iter()
                .any(|case| matches!(case.split, CaseSplit::Audit));
            report["proposal"].as_str().is_some_and(is_proposal_id)
                && selection["selected"].as_str() == Some(selected)
                && rows
                    .iter()
                    .any(|r| r["id"] == selected && r["eligible"] == true)
                && ((!audit_requested && report["audit"].is_null())
                    || report["audit"]["selected"].as_str() == Some(selected))
                && measured_writes(&report["candidates"][selected], study)
        }
        _ => false,
    }
}

fn measured_writes(program: &Value, study: &CooperativeStudy) -> bool {
    let (Some(ids), Some(edits)) = (program["regions"].as_array(), program["edits"].as_array())
    else {
        return false;
    };
    if ids.is_empty() || ids.len() != edits.len() {
        return false;
    }
    let mut used = std::collections::BTreeSet::new();
    ids.iter().zip(edits).all(|(id, row)| {
        let Ok(edit) = serde_json::from_value::<RegionReceipt>(row.clone()) else {
            return false;
        };
        let Some(requested) = study
            .regions
            .iter()
            .find(|r| id.as_str() == Some(r.id.as_str()))
        else {
            return false;
        };
        let elements = requested.rows[1]
            .checked_sub(requested.rows[0])
            .and_then(|rows| rows.checked_mul(requested.cols[1].checked_sub(requested.cols[0])?));
        used.insert(&requested.id)
            && edit.region == *requested
            && elements.is_some_and(|n| n != 0 && n as u64 == edit.numel)
            && edit.op == "low_rank"
            && !edit.dtype.is_empty()
            && is_proposal_id(&edit.before_digest)
            && is_proposal_id(&edit.after_digest)
    })
}

/// Binds the authenticated write acknowledgement to the actual rectangles trialled by this Worker.
pub(super) struct Pending {
    id: String,
    edits: Value,
}

impl Pending {
    pub(super) fn from_trial(state: &Value) -> Option<Self> {
        let report = &state["cooperation"];
        let id = report["proposal"].as_str()?;
        let selected = report["selected"].as_str()?;
        Some(Self {
            id: id.into(),
            edits: report["candidates"][selected]["edits"].clone(),
        })
    }

    pub(super) fn matches(&self, proposal: &str) -> bool {
        self.id == proposal
    }

    pub(super) fn confirms(&self, state: &Value) -> bool {
        state["adopted_proposal"] == self.id && state["edits"] == self.edits
    }
}

/// Previous acknowledged state of a single resident Worker under its session lock.
pub(super) struct Boundary {
    model: String,
    base: Option<String>,
    chain: Option<String>,
    program: Option<String>,
    reference_positions: Option<u64>,
    changed_storage: Option<bool>,
    research_committed: Option<bool>,
    readout_revision: Option<u64>,
    readout_changed: bool,
    strong: bool,
    tokens: Vec<u64>,
    prompt: u64,
    position: u64,
    revision: u64,
    finished: bool,
}

impl Boundary {
    pub(super) fn from_receipt(state: &Value) -> Self {
        // All scalar and token shapes have already been checked by valid_state.
        Self {
            model: state["model"].as_str().unwrap().into(),
            base: state["base_model_digest"].as_str().map(str::to_owned),
            chain: state["weight_chain"].as_str().map(str::to_owned),
            program: state["execution_program_id"].as_str().map(str::to_owned),
            reference_positions: state["reference_positions"].as_u64(),
            changed_storage: state["handoff"]["changed_weight_storage"].as_bool(),
            research_committed: state["research"]["committed"].as_bool(),
            readout_revision: state["readout_revision"].as_u64(),
            readout_changed: (state["research"]["method"] == "readout_rows"
                && state["research"]["readout_changed"] == true)
                || state["invalidated_readout_rows"].is_string(),
            strong: state["weight_digest_kind"] == "torch_state_sha256",
            tokens: state["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_u64().unwrap())
                .collect(),
            prompt: state["prompt_length"].as_u64().unwrap(),
            position: state["position"].as_u64().unwrap(),
            revision: state["revision"].as_u64().unwrap(),
            finished: state["finished"].as_bool().unwrap(),
        }
    }

    pub(super) fn accepts(&self, request: &LiveCall) -> bool {
        if let LiveCall::Peek { expected_readout_revision: Some(expected), .. }
        | LiveCall::Step { expected_readout_revision: Some(expected), .. } = request
        {
            if self.readout_revision != Some(*expected) {
                return false;
            }
        }
        match request {
            LiveCall::Peek {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Research {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Probe {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Step {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Edit {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Handoff {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Cooperate {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Adopt {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Restore {
                expected_position,
                expected_revision,
                ..
            }
            | LiveCall::Close {
                expected_position,
                expected_revision,
                ..
            } => self.position == *expected_position && self.revision == *expected_revision,
            LiveCall::Status { .. } | LiveCall::Parameters { .. } => true,
            LiveCall::Open { .. } | LiveCall::List => false,
        }
    }

    pub(super) fn permits_durable(&self, request: &LiveCall) -> bool {
        match request {
            LiveCall::Adopt {
                save_patch: true, ..
            } => self.strong,
            LiveCall::Restore { patch, .. } => {
                self.strong
                    && self.base.as_ref() == Some(&patch.base_model_digest)
                    && self.chain.as_ref() == Some(&patch.parent_chain)
            }
            _ => true,
        }
    }

    pub(super) fn confirms_parent(&self, patch: &Value) -> bool {
        self.strong && patch["parent_chain"].as_str() == self.chain.as_deref()
    }

    pub(super) fn confirms_research_writes(&self, state: &Value) -> bool {
        let Some(edits) = state["research"]["edits"].as_array() else {
            return false;
        };
        let mut writes = Vec::new();
        for row in edits {
            if !row["parameter"]
                .as_str()
                .is_some_and(|name| !name.is_empty())
                || !["before_digest", "after_digest"]
                    .into_iter()
                    .all(|key| row[key].as_str().is_some_and(is_proposal_id))
            {
                return false;
            }
            if row["before_digest"] != row["after_digest"] {
                let fields = [
                    "after_digest",
                    "before_digest",
                    "cols",
                    "dtype",
                    "flat_range",
                    "parameter",
                    "rows",
                ];
                let projected = fields
                    .into_iter()
                    .filter_map(|key| row.get(key).map(|v| (key.to_owned(), v.clone())))
                    .collect();
                writes.push(Value::Object(projected));
            }
        }
        !writes.is_empty()
            && atlas_check::cooperative_patch::weight_chain(self.chain.as_deref(), &writes)
                .is_ok_and(|expected| state["weight_chain"].as_str() == Some(expected.as_str()))
    }

    pub(super) fn can_advance(&self, request: &LiveCall, next: &Self) -> bool {
        let readout_revision = if next.readout_changed {
            let may_change = matches!(request, LiveCall::Research { .. } | LiveCall::Adopt { .. }
                | LiveCall::Edit { .. } | LiveCall::Restore { .. } | LiveCall::Handoff { .. });
            if !may_change || self.readout_revision == Some(u64::MAX) || self.readout_revision.is_none() {
                return false;
            }
            self.readout_revision.and_then(|revision| revision.checked_add(1))
        } else {
            self.readout_revision
        };
        if self.model != next.model
            || readout_revision != next.readout_revision
            || self.base != next.base
            || self.strong != next.strong
            || self.prompt != next.prompt
        {
            return false;
        }
        if matches!(request, LiveCall::Research { .. }) {
            let Some(committed) = next.research_committed else {
                return false;
            };
            if self.finished || (self.chain != next.chain) != committed {
                return false;
            }
        } else if !matches!(
            request,
            LiveCall::Adopt { .. }
                | LiveCall::Edit { .. }
                | LiveCall::Restore { .. }
                | LiveCall::Handoff { .. }
        ) && self.chain != next.chain
        {
            return false;
        }
        if !matches!(request, LiveCall::Handoff { .. }) && self.program != next.program {
            return false;
        }
        if matches!(request, LiveCall::Handoff { .. })
            && next.changed_storage == Some(false)
            && self.chain != next.chain
        {
            return false;
        }
        if let LiveCall::Step {
            reference_token, ..
        } = request
        {
            let valid_refs = match (self.reference_positions, next.reference_positions) {
                (Some(prev), Some(next_pos)) => {
                    prev.checked_add(u64::from(reference_token.is_some())) == Some(next_pos)
                }
                (None, None) => reference_token.is_none(),
                _ => false,
            };
            return self.revision == next.revision
                && valid_refs
                && next.tokens.len() == self.tokens.len() + 1
                && next.tokens.starts_with(&self.tokens);
        }
        let revision = match request {
            LiveCall::Research { .. } if next.research_committed == Some(true) => {
                self.revision.checked_add(1)
            }
            LiveCall::Handoff { .. } if self.program != next.program => {
                self.revision.checked_add(1)
            }
            LiveCall::Edit { .. } | LiveCall::Adopt { .. } | LiveCall::Restore { .. } => {
                self.revision.checked_add(1)
            }
            _ => Some(self.revision),
        };
        self.tokens == next.tokens
            && self.reference_positions == next.reference_positions
            && self.finished == next.finished
            && revision == Some(next.revision)
    }
}
