//! Compact comparison rows for the monitor. Full studies and case panels stay in task receipts.

use atlas_core::dynamics::{CandidateReading, CooperativeReading, InteractionReading};
use serde_json::Value;

fn reading(row: &Value) -> Option<CandidateReading> {
    Some(CandidateReading {
        id: row["id"].as_str()?.into(),
        eligible: row["eligible"].as_bool()?,
        gain: row["gain"].as_f64()?,
        global_regression: row["global_regression"].as_f64()?,
        worst_group_regression: row["worst_group_regression"].as_f64()?,
        worst_retention: row["worst_retention"].as_f64()?,
        reason: row["reasons"]
            .as_array()
            .and_then(|v| v.first())
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

pub(super) fn project(report: &Value) -> Option<CooperativeReading> {
    // A journal frame is bounded independently of the caller's actual research budget.
    const DISPLAY_ROWS: usize = 128;
    let validation = &report["validation"];
    let rows = validation["candidates"].as_array()?;
    let selection = report
        .get("intersection_selection")
        .filter(|v| !v.is_null())
        .unwrap_or(validation);
    let winner = selection["selected"].as_str();
    let mut candidates: Vec<_> = rows.iter().take(DISPLAY_ROWS).filter_map(reading).collect();
    if let Some(id) = winner {
        if !candidates.iter().any(|candidate| candidate.id == id) {
            if let Some(row) = rows.iter().find(|row| row["id"] == id).and_then(reading) {
                if candidates.len() == DISPLAY_ROWS {
                    candidates.pop();
                }
                candidates.push(row);
            }
        }
    }
    let interactions = validation["interactions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| {
            candidates
                .iter()
                .any(|candidate| row["joint"] == candidate.id)
        })
        .take(DISPLAY_ROWS)
        .filter_map(|row| {
            Some(InteractionReading {
                joint: row["joint"].as_str()?.into(),
                mean_abs_nats: row["reading"]["mean_abs_interaction"].as_f64()?,
            })
        })
        .collect();
    let audit = report["audit"]["candidates"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["id"].as_str() == winner))
        .and_then(reading);
    let visible: std::collections::BTreeSet<_> = candidates
        .iter()
        .map(|candidate| candidate.id.as_str())
        .collect();
    let original = report["original_validation"]["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["id"].as_str().is_some_and(|id| visible.contains(id)))
        .filter_map(reading)
        .collect();
    Some(CooperativeReading {
        study_id: report["study_id"].as_str()?.into(),
        eligible: report["status"] == "eligible",
        proposal: report["proposal"].as_str().map(str::to_owned),
        validation_selected: winner.map(str::to_owned),
        origin_revision: report
            .get("lineage")
            .filter(|id| !id.is_null())
            .and_then(|_| report["origin_revision"].as_u64()),
        original,
        candidate_count: rows.len(),
        candidates,
        audit,
        interactions,
        forwards: report["counters"]["forwards"].as_u64()?,
        backwards: report["counters"]["backwards"].as_u64()?,
    })
}
