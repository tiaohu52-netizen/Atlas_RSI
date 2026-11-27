//! A trace joins submissions to the exact case report, receipt and projected root. It never
//! counts the number of routes as independent experiments and is not a second judge.

use super::super::{
    arena::{ArenaReport, Arm, Submission},
    surface::Split,
    Record,
};
use super::REROUTE_TARGET;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CooperativeCaseRecord {
    /// This consumer's evidence boundary, also when used without a live catalog replay.
    pub scope: String,
    pub case_id: String,
    pub subject: String,
    pub catalog_digest: String,
    pub cooperation_report_digest: String,
    /// Canonical shared-plan receipt address (atlas_capability::receipt_digest); no route = None.
    pub execution_receipt_digest: Option<String>,
    /// Competing forecasts of the same single observation, not independent samples.
    pub routes: Vec<CooperativeRouteRecord>,
    pub menu_gap: Option<String>,
    /// Empty for unopened dev offers; there was no committed submission on those tasks.
    pub selections: Vec<CooperativeSelectionRecord>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CooperativeRouteRecord {
    /// Stable rooted DAG identity is exactly the opaque arena theory id.
    pub route_id: String,
    pub operation: String,
    /// Local root in this case's exact merged receipt (not a theory id).
    pub root: String,
    pub status: String,
    pub estimator: Option<String>,
    pub prediction: Option<f64>,
    pub gap: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CooperativeSelectionRecord {
    pub task: usize,
    pub binding_digest: String,
    pub split: Split,
    pub arm: Arm,
    /// Contains the epoch, frozen instrument, selected route/answer, dev receipt and commitment.
    pub submission: Submission,
}

/// Link already-committed choices. Neither the reference nor correctness is read here.
pub(in super::super) fn link_selections(
    records: &mut [Record],
    arena: &ArenaReport,
) -> Result<(), String> {
    let by_case: BTreeMap<_, _> = records
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.cooperation.as_ref().map(|c| (c.case_id.clone(), i)))
        .collect();
    let mut by_task = BTreeMap::new();
    for (task, card) in arena.tasks.iter().enumerate() {
        if let Some(&index) = by_case.get(&card.case_id) {
            if card.question.target != REROUTE_TARGET
                || card.instance_digest != records[index].instance_digest
            {
                return Err(format!(
                    "{}: arena task does not match controlled routing case",
                    card.case_id
                ));
            }
            by_task.insert(task, index);
        }
    }
    if by_task.len() != by_case.len() {
        return Err("missing or duplicate controlled arena task".into());
    }
    for arm in &arena.arms {
        let openings = arm
            .dev
            .iter()
            .map(|r| &r.opening)
            .chain(&arm.final_openings);
        for opening in openings {
            if let Some(&index) = by_task.get(&opening.task) {
                let case = records[index]
                    .cooperation
                    .as_mut()
                    .ok_or("missing cooperative record")?;
                let card = &arena.tasks[opening.task];
                for judged in &opening.by_epoch {
                    case.selections.push(CooperativeSelectionRecord {
                        task: opening.task,
                        binding_digest: card.binding_digest.clone(),
                        split: card.split,
                        arm: arm.arm,
                        submission: judged.submission.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}
