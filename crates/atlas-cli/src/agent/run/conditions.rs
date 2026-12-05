//! 条件判定：步骤什么时候可以跑、什么时候算跑完。

use super::*;

pub(super) fn condition_mentions(cond: &StepCondition, step_id: &str) -> bool {
    match cond {
        StepCondition::Always => false,
        StepCondition::StepStatus { step, .. } | StepCondition::PointerEquals { step, .. } => {
            step == step_id
        }
        StepCondition::All { conditions } | StepCondition::Any { conditions } => {
            conditions.iter().any(|c| condition_mentions(c, step_id))
        }
        StepCondition::Not { condition } => condition_mentions(condition, step_id),
    }
}

pub(super) fn evaluate_condition(cond: &StepCondition, task: &Task) -> Result<bool, Fault> {
    match cond {
        StepCondition::Always => Ok(true),
        StepCondition::StepStatus { step, status } => {
            let actual = task
                .steps
                .iter()
                .find(|s| s.id == *step)
                .and_then(|s| s.attempts.last())
                .map(|a| status_label(a.status));
            Ok(actual == Some(status.as_str()))
        }
        StepCondition::PointerEquals {
            step,
            pointer,
            equals,
        } => {
            let Some(step_rec) = task.steps.iter().find(|s| s.id == *step) else {
                return Ok(false);
            };
            let Some(last) = step_rec.attempts.last() else {
                return Ok(false);
            };
            if last.status == StepStatus::Skipped || !last.artifact.is_file() {
                return Ok(false);
            }
            let doc = if let Some(typed) = task.ready_output(step)? {
                typed.value
            } else {
                jsonio::read_json(&last.artifact)?
            };
            let selected = if pointer.is_empty() {
                Some(&doc)
            } else {
                doc.pointer(pointer)
            };
            Ok(selected == Some(equals))
        }
        StepCondition::All { conditions } => {
            for child in conditions {
                if !evaluate_condition(child, task)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        StepCondition::Any { conditions } => {
            for child in conditions {
                if evaluate_condition(child, task)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        StepCondition::Not { condition } => Ok(!evaluate_condition(condition, task)?),
    }
}

pub(super) fn step_is_terminal(task: &Task, id: &str) -> bool {
    task.steps.iter().find(|s| s.id == id).is_some_and(|s| {
        s.next.is_none()
            && s.attempts
                .last()
                .is_some_and(|a| a.status != StepStatus::Running)
    })
}

pub(super) fn worker_one_shot(request: &Value) -> bool {
    request.get("op").and_then(Value::as_str) == Some("command")
        || request.get("backend").is_some()
        || request.get("quantity").is_some()
}

pub(super) fn serial_only(task: &Task, request: &StepRequest) -> bool {
    if task.evolution.is_some() || request.loop_spec.is_some() {
        return true;
    }
    match &request.action {
        Action::Live { .. } => true,
        Action::Worker {
            request: worker_request,
            ..
        } => !worker_one_shot(worker_request),
        _ => false,
    }
}
