//! A live task saves the complete control receipt, including its scientific artifact.

use atlas_check::CheckEntry;
use atlas_core::{
    cooperative_edit::SCHEMA_COOPERATIVE_EDIT_REPORT,
    cooperative_patch::{CooperativePatch, SCHEMA_COOPERATIVE_PATCH},
};
use serde::Deserialize;
use serde_json::Value;

pub(super) fn live_output<'a>(
    state: &'a Value,
    requested: Option<&str>,
) -> Option<(&'a Value, CheckEntry)> {
    if state.get("schema").is_some() || state.get("session")?.as_str()?.is_empty() {
        return None;
    }
    let (value, kind, paired) = if state["cooperation"]["schema"] == SCHEMA_COOPERATIVE_EDIT_REPORT
    {
        let report = &state["cooperation"];
        (
            report,
            "cooperative_edit_report",
            atlas_check::resident_boundary::matches_trial(state, report),
        )
    } else if state["patch"]["schema"] == SCHEMA_COOPERATIVE_PATCH {
        let v = &state["patch"];
        let paired = CooperativePatch::deserialize(v).is_ok_and(|p| {
            atlas_check::resident_boundary::at_token_boundary(state)
                && state["revision"]
                    .as_u64()
                    .is_some_and(|revision| revision > 0)
                && state["effective_position"] == state["position"]
                && state["adopted_proposal"] == p.proposal
                && atlas_check::cooperative_patch::matches_writes(state, &p)
        });
        (v, "cooperative_patch", paired)
    } else {
        return None;
    };
    if requested.is_some_and(|k| k != kind) {
        return None;
    }
    Some((
        value,
        CheckEntry {
            name: "resident_receipt.boundary".into(),
            ok: paired,
            details: if paired {
                Vec::new()
            } else {
                vec!["会话控制回执与科学产物的模型、位置、修订或实际写入不一致".into()]
            },
        },
    ))
}

pub(super) fn check_nested_operation(artifact: &Value, report: &mut atlas_check::CheckReport) {
    if artifact["schema"] != atlas_assembly::SCHEMA_OPERATION_RESULT {
        return;
    }
    let output = &artifact["output"];
    let value = &output["value"];
    if output["schema"] != value["schema"] {
        return;
    }
    let kind = match value["schema"].as_str() {
        Some(SCHEMA_COOPERATIVE_EDIT_REPORT) => "cooperative_edit_report",
        Some(SCHEMA_COOPERATIVE_PATCH) => "cooperative_patch",
        _ => return,
    };
    let nested = atlas_check::check_artifact(kind, value);
    report.ok &= nested.ok;
    report.checks.extend(nested.checks);
}
