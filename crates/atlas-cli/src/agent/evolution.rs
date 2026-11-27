//! Compile a finite, explicitly authorized evolution into normal saved live operations.
//! Each adopted revision becomes the parent actually measured by the following round.

use std::collections::{BTreeMap, BTreeSet};

use atlas_assembly::Resolver;
use atlas_core::cooperative_edit::{
    CaseRole, CaseSplit, CooperativeStudy, EditCase, SCHEMA_COOPERATIVE_EDIT_STUDY,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    run,
    task::{
        runtime, Action, Attempt, StepRequest, StepStatus, Task, TaskRequest, Tasks, REQUEST_SCHEMA,
    },
};
use crate::{jsonio, Fault};

pub(super) use atlas_assembly::cooperative::{CycleRequest, StudyInput, CYCLE_SCHEMA};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct CycleState {
    pub rounds: usize,
    pub adopted: usize,
    pub session: String,
    pub origin_revision: u64,
    pub max_forwards: usize,
    pub max_backwards: usize,
    pub forwards: usize,
    pub backwards: usize,
    pub stopped: Option<String>,
}

impl CycleState {
    pub fn after_step(&mut self, attempt: &Attempt, status: StepStatus) -> Result<(), Fault> {
        if status != StepStatus::Ready {
            self.stopped = Some("failed".into());
            return Ok(());
        }
        let state: Value = jsonio::read_json(&attempt.artifact)?;
        match attempt.request.action.label().as_ref() {
            "live.cooperate" => {
                let count = |key: &str| {
                    state["cooperation"]["counters"][key]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| Fault::Runtime(format!("Missing measured count {key}")))
                };
                self.forwards = self
                    .forwards
                    .checked_add(count("forwards")?)
                    .ok_or_else(|| Fault::Runtime("forward count overflow".into()))?;
                self.backwards = self
                    .backwards
                    .checked_add(count("backwards")?)
                    .ok_or_else(|| Fault::Runtime("backward count overflow".into()))?;
                if self.forwards > self.max_forwards || self.backwards > self.max_backwards {
                    return Err(Fault::Runtime("Worker exceeded cycle budget".into()));
                }
            }
            "live.adopt" if state["adoption"]["status"] == "skipped" => {
                self.stopped = Some("rejected".into())
            }
            "live.adopt" => {
                if state["adopted_proposal"]
                    .as_str()
                    .map_or(true, str::is_empty)
                {
                    return Err(Fault::Runtime("Missing adoption receipt".into()));
                }
                self.adopted += 1;
                if self.adopted == self.rounds {
                    self.stopped = Some("round_limit".into());
                }
            }
            _ => {
                return Err(Fault::Runtime(
                    "Unexpected step in a bounded evolution".into(),
                ))
            }
        }
        Ok(())
    }
}

fn invalid(reason: impl Into<String>) -> Fault {
    Fault::Usage(reason.into())
}

/// Tracks exact supervised transitions. Shared conditioning text alone is legitimate.
fn register_cases(
    rows: &[EditCase],
    round: usize,
    seen: &mut BTreeMap<[u8; 32], (CaseSplit, usize)>,
) -> Result<(), Fault> {
    for row in rows {
        let next = row
            .position
            .checked_add(1)
            .ok_or_else(|| invalid("position overflow"))?;
        let prefix = row
            .input_ids
            .get(..next)
            .ok_or_else(|| invalid(format!("{}: invalid position", row.id)))?;
        let mut h = Sha256::new();
        for token in prefix {
            h.update(token.to_le_bytes());
        }
        for path in &row.accepted {
            let mut path_hash = h.clone();
            for token in path {
                path_hash.update(token.to_le_bytes());
                let edge: [u8; 32] = path_hash.clone().finalize().into();
                if let Some(&(split, prior)) = seen.get(&edge) {
                    if split != row.split || (split == CaseSplit::Audit && prior != round) {
                        return Err(invalid(format!(
                            "{}: sealed or cross-partition prediction reused in round {}",
                            row.id,
                            round + 1
                        )));
                    }
                } else {
                    seen.insert(edge, (row.split, round));
                }
            }
        }
    }
    Ok(())
}

fn compile(
    request: &CycleRequest,
    studies: Vec<CooperativeStudy>,
) -> Result<(TaskRequest, CycleState), Fault> {
    let n = studies.len();
    if request.schema != CYCLE_SCHEMA
        || request.id.trim().is_empty()
        || request.goal.trim().is_empty()
        || request.session.trim().is_empty()
        || n == 0
        || request.expected_revision.checked_add(n as u64).is_none()
    {
        return Err(invalid(
            "invalid cycle identity, starting boundary or round count",
        ));
    }
    let mut edges = BTreeMap::new();
    let mut steps = Vec::new();
    let (mut forwards, mut backwards) = (0usize, 0usize);
    let mut panel = None;
    let mut prior = None;
    for (index, mut study) in studies.into_iter().enumerate() {
        if study.schema != SCHEMA_COOPERATIVE_EDIT_STUDY
            || study.lineage.is_some()
            || study.origin_revision.is_some()
        {
            return Err(invalid(
                "cycle studies must leave their lineage and origin_revision to the task",
            ));
        }
        let audit_roles: BTreeSet<_> = study
            .cases
            .iter()
            .filter(|c| c.split == CaseSplit::Audit)
            .map(|c| matches!(c.role, CaseRole::Retain))
            .collect();
        if audit_roles.len() != 2 {
            return Err(invalid(
                "each automatic round requires fresh goal and retention audit observations",
            ));
        }
        let validation: Vec<_> = study
            .cases
            .iter()
            .filter(|c| c.split == CaseSplit::Validation)
            .collect();
        let fixed = serde_json::to_vec(&(
            &study.regions,
            &study.policy,
            &study.references,
            &validation,
        ))
        .map_err(runtime)?;
        let digest = Sha256::digest(fixed);
        if panel.as_ref().is_some_and(|old| old != &digest) {
            return Err(invalid(
                "cycle validation panel, write locks, reference or policy changed",
            ));
        }
        panel = Some(digest);
        register_cases(&study.cases, index, &mut edges)?;
        forwards = forwards
            .checked_add(study.budget.max_forwards)
            .ok_or_else(|| invalid("forward budgets overflow"))?;
        backwards = backwards
            .checked_add(study.budget.max_backwards)
            .ok_or_else(|| invalid("backward budgets overflow"))?;
        if forwards > request.max_forwards || backwards > request.max_backwards {
            return Err(invalid(
                "sum of round budgets exceeds the authorized cycle budget",
            ));
        }
        study.lineage = Some(request.id.clone());
        study.origin_revision = Some(request.expected_revision);
        let trial = format!("trial-{}", index + 1);
        let apply = format!("adopt-{}", index + 1);
        let mut call = json!({"action":"cooperate","study":study});
        if prior.is_none() {
            call["session"] = json!(request.session);
            call["expected_position"] = json!(request.expected_position);
            call["expected_revision"] = json!(request.expected_revision);
        }
        let mut trial_step = StepRequest::new(
            trial.clone(),
            Action::Live {
                request: call,
                after: prior.take(),
                if_eligible: false,
            },
        );
        trial_step.actor = Some("Atlas".into());
        steps.push(trial_step);
        let mut apply_step = StepRequest::new(
            apply.clone(),
            Action::Live {
                request: json!({"action":"adopt","save_patch":request.save_patches}),
                after: Some(trial),
                if_eligible: true,
            },
        );
        apply_step.actor = Some("Atlas".into());
        steps.push(apply_step);
        prior = Some(apply);
    }
    let state = CycleState {
        rounds: n,
        adopted: 0,
        session: request.session.clone(),
        origin_revision: request.expected_revision,
        max_forwards: request.max_forwards,
        max_backwards: request.max_backwards,
        forwards: 0,
        backwards: 0,
        stopped: None,
    };
    Ok((
        TaskRequest {
            schema: REQUEST_SCHEMA.into(),
            id: request.id.clone(),
            goal: request.goal.clone(),
            budget: steps.len() as u64,
            steps,
            store: request.store.clone(),
            workspace: None,
            solve: None,
            auto_promote: false,
            hooks: Vec::new(),
        },
        state,
    ))
}

pub(super) fn start(tasks: &Tasks, mut request: CycleRequest) -> Result<Task, Fault> {
    let cwd = std::env::current_dir().map_err(runtime)?;
    let workspace = super::workspace_path(&cwd);
    let path = request
        .store
        .as_ref()
        .map_or_else(|| tasks.default_store(&workspace), |p| workspace.join(p));
    let mut store = None;
    let mut studies = Vec::new();
    for input in std::mem::take(&mut request.rounds) {
        studies.push(match input {
            StudyInput::Study(study) => study,
            StudyInput::Binding(binding) => {
                if binding.declared_schema() != SCHEMA_COOPERATIVE_EDIT_STUDY {
                    return Err(invalid("expected a typed cooperative study"));
                }
                if store.is_none() {
                    store = Some(atlas_store::Store::open(&path).map_err(runtime)?);
                }
                let known = BTreeMap::new();
                let steps = BTreeMap::new();
                let val = Resolver::new(store.as_ref(), &known, &steps)
                    .resolve_named("study", &binding)
                    .map_err(|e| invalid(e.message))?;
                serde_json::from_value(val.value).map_err(runtime)?
            }
        });
    }
    let (program, state) = compile(&request, studies)?;
    let task = tasks.create_with_cycle(program, Some(state))?;
    run::background(tasks, &task.id, None, false, false, 1)
}

#[cfg(test)]
mod tests;
