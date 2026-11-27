use super::*;
use crate::agent::task::Step;
use serde_json::json;
use std::path::PathBuf;

fn invoke_request(id: &str, depends_on: Vec<String>) -> StepRequest {
    let mut request = StepRequest::new(
        id,
        Action::Invoke {
            invocation: atlas_assembly::Invocation {
                operation: "compute.evaluate".into(),
                inputs: BTreeMap::new(),
                id: None,
            },
            variant: None,
        },
    );
    request.depends_on = depends_on;
    request
}

fn queued(id: &str, depends_on: Vec<String>) -> Step {
    Step {
        id: id.into(),
        next: Some(invoke_request(id, depends_on)),
        attempts: Vec::new(),
    }
}

fn attempt(request: StepRequest, status: StepStatus) -> Attempt {
    Attempt {
        number: 1,
        request,
        started_ms: 0,
        ended_ms: None,
        elapsed_ms: None,
        status,
        artifact: PathBuf::from("attempt.json"),
        stderr: None,
        result_schema: None,
        binding: None,
        has_output: false,
        issues: Vec::new(),
        error: None,
    }
}

fn task(steps: Vec<Step>) -> Task {
    Task {
        schema: "atlas.agent_task/1".into(),
        id: "t".into(),
        goal: "g".into(),
        workspace: PathBuf::from("."),
        store: PathBuf::from("."),
        compositions: None,
        math_methods: None,
        budget: 100,
        used: 0,
        paused: false,
        auto_promote: false,
        hooks: Vec::new(),
        hook_events_count: 0,
        evolution: None,
        steps,
    }
}

fn batch_ids(batch: &[(usize, Attempt)]) -> Vec<String> {
    batch
        .iter()
        .map(|(_, attempt)| attempt.request.id.clone())
        .collect()
}

#[test]
fn interrupt_marks_every_running_attempt_and_resume_requeues_them() {
    let mut record = task(vec![
        queued("a", vec![]),
        queued("b", vec![]),
        queued("c", vec![]),
    ]);
    for index in 0..2 {
        let request = record.steps[index].next.take().unwrap();
        record.steps[index]
            .attempts
            .push(attempt(request, StepStatus::Running));
    }
    let request = record.steps[2].next.take().unwrap();
    record.steps[2]
        .attempts
        .push(attempt(request, StepStatus::Ready));
    assert!(record.interrupt());
    assert_eq!(record.steps[0].attempts[0].status, StepStatus::Interrupted);
    assert_eq!(record.steps[1].attempts[0].status, StepStatus::Interrupted);
    assert_eq!(record.steps[2].attempts[0].status, StepStatus::Ready);
    assert_eq!(record.requeue_interrupted(), 2);
    assert!(record.steps[0].next.is_some());
    assert!(record.steps[1].next.is_some());
    assert!(record.steps[2].next.is_none());
    assert_eq!(record.requeue_interrupted(), 0);
}

#[test]
fn begin_batches_independent_steps_and_holds_dependents() {
    let mut record = task(vec![
        queued("a", vec![]),
        queued("b", vec![]),
        queued("c", vec!["a".into()]),
    ]);
    let (batch, skipped) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert!(skipped.is_empty());
    assert_eq!(batch_ids(&batch), vec!["a", "b"]);
    assert_eq!(record.used, 2);
    assert!(record.steps[2].next.is_some());
}

#[test]
fn begin_releases_dependents_once_parents_are_terminal() {
    let mut record = task(vec![
        queued("a", vec![]),
        queued("c", vec!["a".into()]),
    ]);
    let request = record.steps[0].next.take().unwrap();
    record.steps[0]
        .attempts
        .push(attempt(request, StepStatus::Ready));
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert_eq!(batch_ids(&batch), vec!["c"]);
}

#[test]
fn live_and_resident_worker_steps_run_alone() {
    let mut record = task(vec![
        Step {
            id: "live".into(),
            next: Some(StepRequest::new(
                "live",
                Action::Live {
                    request: json!({"action": "status"}),
                    after: None,
                    if_eligible: false,
                },
            )),
            attempts: Vec::new(),
        },
        queued("a", vec![]),
    ]);
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert_eq!(batch_ids(&batch), vec!["live"]);
    assert!(record.steps[1].next.is_some());

    let mut record = task(vec![
        queued("a", vec![]),
        Step {
            id: "resident".into(),
            next: Some(StepRequest::new(
                "resident",
                Action::Worker {
                    request: json!({"op": "distribution_compare"}),
                    options: BTreeMap::new(),
                    bindings: BTreeMap::new(),
                    output_schema: None,
                },
            )),
            attempts: Vec::new(),
        },
    ]);
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert_eq!(batch_ids(&batch), vec!["a"]);
    assert!(record.steps[1].next.is_some());
}

#[test]
fn one_shot_workers_share_a_parallel_batch() {
    let mut record = task(vec![
        Step {
            id: "w1".into(),
            next: Some(StepRequest::new(
                "w1",
                Action::Worker {
                    request: json!({"op": "command"}),
                    options: BTreeMap::new(),
                    bindings: BTreeMap::new(),
                    output_schema: None,
                },
            )),
            attempts: Vec::new(),
        },
        Step {
            id: "w2".into(),
            next: Some(StepRequest::new(
                "w2",
                Action::Worker {
                    request: json!({"op": "command"}),
                    options: BTreeMap::new(),
                    bindings: BTreeMap::new(),
                    output_schema: None,
                },
            )),
            attempts: Vec::new(),
        },
    ]);
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert_eq!(batch_ids(&batch), vec!["w1", "w2"]);
}

#[test]
fn paused_or_exhausted_tasks_begin_nothing() {
    let mut record = task(vec![queued("a", vec![])]);
    record.paused = true;
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert!(batch.is_empty());
    record.paused = false;
    record.used = record.budget;
    let (batch, _) = begin(&mut record, Path::new("."), None, 4).unwrap();
    assert!(batch.is_empty());
}

#[test]
fn parallel_cap_bounds_the_batch() {
    let mut record = task(vec![
        queued("a", vec![]),
        queued("b", vec![]),
        queued("c", vec![]),
    ]);
    let (batch, _) = begin(&mut record, Path::new("."), None, 2).unwrap();
    assert_eq!(batch_ids(&batch), vec!["a", "b"]);
    assert!(record.steps[2].next.is_some());
}