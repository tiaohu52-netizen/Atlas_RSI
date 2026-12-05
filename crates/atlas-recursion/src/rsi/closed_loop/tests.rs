use std::sync::Arc;

use atlas_capability::{ArtifactRef, CapabilityClosureRequest};
use crate::rsi::events::{RsiEventKind, RsiObserver};
use crate::rsi::proposals::PROPOSAL_AUTHORITY;
use crate::rsi::virtual_model::{capture_placebo_effects, capture_placebo_violations};

use super::*;
use crate::ROLE_F3_CALIBRATION;
use atlas_capability::{OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST};

fn sample_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.input/1".into()],
        operations: vec![OperationSpec {
            id: "demo.derive".into(),
            component: "demo".into(),
            inputs: vec![OperationPort {
                role: "source".into(),
                schema: "atlas.missing/1".into(),
                required: true,
                value: None,
            }],
            constraints: vec![],
            output_schema: "atlas.derived/1".into(),
            read_only: true,
            deterministic: true,
        }],
        max_depth: 16,
        max_nodes: 256,
    }
}

#[test]
fn closed_loop_emits_ordered_lifecycle_events() {
    let observer = Arc::new(crate::rsi::events::EventLogObserver::default());
    let observers: Vec<Arc<dyn RsiObserver>> = vec![observer.clone()];
    let request = RsiClosedLoopRequest::standard(7, 1, sample_closure());
    let report = run_closed_loop_observed(&request, &observers).expect("observed loop");
    let events = observer.events();
    assert_eq!(events.first().unwrap().kind, RsiEventKind::DebtsInventoried);
    assert_eq!(events.last().unwrap().kind, RsiEventKind::LoopCompleted);
    assert!(events.iter().any(|event| event.kind == RsiEventKind::FactorsGathered));
    assert!(events.iter().any(|event| event.kind == RsiEventKind::FactorsScored));
    assert!(events.iter().all(|event| event.authority == PROPOSAL_AUTHORITY));
    assert!(closed_loop_violations(&report).is_empty());
}

#[test]
fn closed_loop_runs_multiple_rounds_and_passes_replay() {
    let req = RsiClosedLoopRequest::standard(7, 2, sample_closure());
    let report = run_closed_loop(&req).expect("closed loop succeeds");
    assert_eq!(report.rounds.len(), 2);
    assert!(report.total_accepted_challenges >= 1);
    assert!(report.total_debt_burned >= 1);
    assert!(closed_loop_violations(&report).is_empty());

    // Feedback policy must advance from round 1 to round 2
    assert!(report.rounds[1]
        .specimen_proposal
        .request
        .prior_feedback
        .is_some());
}

#[test]
fn closed_loop_seeds_caller_roots_so_request_ports_are_not_debts() {
    let mut closure = sample_closure();
    closure.operations.push(OperationSpec {
        id: "demo.entry".into(),
        component: "demo".into(),
        inputs: vec![OperationPort {
            role: "request".into(),
            schema: "atlas.demo_request/1".into(),
            required: true,
            value: None,
        }],
        constraints: vec![],
        output_schema: "atlas.demo/1".into(),
        read_only: true,
        deterministic: true,
    });
    let req = RsiClosedLoopRequest::standard(7, 1, closure);
    let report = run_closed_loop(&req).expect("closed loop succeeds");
    assert!(report.catalog_entry_ports >= 1);
    assert!(report.caller_roots_seeded >= 1);
    // 内部缺口 atlas.missing/1 仍是工单；请求入口不是。
    assert_eq!(report.initial_catalog_debt_tickets, 1);
    assert!(closed_loop_violations(&report).is_empty());
}

#[test]
fn closed_loop_participates_as_f3_calibration_standard() {
    let req = RsiClosedLoopRequest::standard(7, 1, sample_closure());
    assert_eq!(req.initial_model.role, ROLE_F3_CALIBRATION);
    assert!(!req.initial_model.placebo_axes.is_empty());
    let report = run_closed_loop(&req).expect("closed loop succeeds");
    assert_eq!(report.final_model.role, ROLE_F3_CALIBRATION);
    assert!(!report.final_model.placebo_axes.is_empty());
    assert!(closed_loop_violations(&report).is_empty());
}

#[test]
fn closed_loop_replay_catches_tampering() {
    let req = RsiClosedLoopRequest::standard(11, 2, sample_closure());
    let mut report = run_closed_loop(&req).expect("closed loop succeeds");
    report.total_debt_burned += 99;
    let v = closed_loop_violations(&report);
    assert!(!v.is_empty());
}

#[test]
fn closed_loop_factor_engine_drives_challenges_and_rotates_carriers() {
    let req = RsiClosedLoopRequest::standard(7, 4, sample_closure());
    let report = run_closed_loop(&req).expect("closed loop succeeds");
    assert_eq!(report.rounds.len(), 4);

    let mut carriers = Vec::new();
    for round in &report.rounds {
        assert!(round.challenge.id.starts_with("factor."));
        let factor_name = round
            .challenge
            .id
            .strip_prefix("factor.")
            .and_then(|rest| rest.strip_suffix(&format!(".round{}", round.round)))
            .expect("挑战 id 必须形如 factor.<factor_id>.round<r>");
        assert_eq!(factor_name, round.factor.selected_factor_id);
        carriers.push(round.factor.selected_factor_id.clone());
    }

    carriers.sort();
    carriers.dedup();
    assert!(carriers.len() >= 2, "四轮里至少应出现两种不同的载体因子");
    assert_ne!(
        report.rounds[0].factor.selected_factor_id, report.rounds[1].factor.selected_factor_id,
        "第二轮不得复用第一轮的近因载体"
    );
}

#[test]
fn closed_loop_replay_catches_factor_audit_tampering() {
    let req = RsiClosedLoopRequest::standard(7, 2, sample_closure());
    let mut report = run_closed_loop(&req).expect("closed loop succeeds");
    report.rounds[0]
        .factor
        .audit_trail
        .first_mut()
        .expect("因子审计轨迹非空")
        .total_score += 1.0;
    let v = closed_loop_violations(&report);
    assert!(!v.is_empty());
}

#[test]
fn closed_loop_dispatches_lab_artifacts_when_enabled() {
    let mut req = RsiClosedLoopRequest::standard(7, 1, sample_closure());
    req.auto_dispatch_lab = true;
    let observer = Arc::new(crate::rsi::events::EventLogObserver::default());
    let observers: Vec<Arc<dyn RsiObserver>> = vec![observer.clone()];
    let dispatcher: LabDispatcher = Arc::new(|dispatch| {
        assert_eq!(dispatch.round, 1);
        Ok(vec![ArtifactRef {
            schema: "atlas.continuous_equivalence_report/1".into(),
            kind: "continuous_equivalence_report".into(),
            level: "L2".into(),
            precision: Some("P1".into()),
            digest: format!("sha256:{}", "c".repeat(64)),
            id: format!("lab:r{}", dispatch.round),
        }])
    });
    let report = run_closed_loop_with_lab(&req, &observers, Some(&dispatcher))
        .expect("auto lab closed loop");
    assert_eq!(report.lab_artifacts.len(), 1);
    assert_eq!(report.rounds[0].dispatched_lab_artifacts.len(), 1);
    assert!(closed_loop_violations(&report).is_empty());
    let events = observer.events();
    assert!(events.iter().any(|e| e.kind == RsiEventKind::LabDispatchRequested));
    assert!(events.iter().any(|e| e.kind == RsiEventKind::LabArtifactsObserved));
}

/// 闭环真的消费安慰剂结构：闭环拿去研究的那份捕获必须携带声明的每条安慰剂轴。
///
/// 缺陷态（红）：闭环消费的捕获里没有任何安慰剂轴的痕迹——证书上的安慰剂证据
/// 只在 substrate 侧，闭环研究的对象里没有死通路。
#[test]
fn closed_loop_consumes_the_placebo_structure_of_its_capture() {
    let req = RsiClosedLoopRequest::standard(7, 2, sample_closure());
    let report = run_closed_loop(&req).expect("closed loop succeeds");
    assert!(
        report.total_accepted_challenges >= 1,
        "闭环至少要接受一个挑战，才谈得上消费捕获：{:?}",
        report.total_accepted_challenges
    );
    let (model, atlas) = report
        .rounds
        .iter()
        .find_map(|round| {
            round
                .coevolution
                .rounds
                .iter()
                .find_map(|item| item.atlas.as_ref())
                .map(|atlas| (&round.coevolution.final_certificate.spec, atlas))
        })
        .expect("闭环里必须有一份 RSI 证据");
    let capture = &atlas.rsi_report.request.capture;
    for axis in &model.placebo_axes {
        let witnesses = capture
            .sealed
            .tasks
            .iter()
            .filter(|task| task.id.contains(&axis.name))
            .count();
        println!(
            "closed_loop_gap_evidence: 轴 {} 在闭环研究的 sealed 捕获里的见证任务数 = {}",
            axis.name, witnesses
        );
        assert!(
            witnesses >= 1,
            "闭环研究的捕获必须携带声明的安慰剂轴：{}",
            axis.name
        );
    }
    // 效应从捕获内容实测：V1/V2 的死通路在闭环研究的对象里效应恰为零。
    let effects = capture_placebo_effects(capture, model);
    assert_eq!(
        effects.len(),
        model.placebo_axes.len(),
        "闭环研究的捕获必须逐条携带声明的安慰剂轴：{:?}",
        effects
    );
    for effect in &effects {
        assert_eq!(effect.pairs, 3, "每个 split 一对见证任务：{:?}", effect);
        assert_eq!(
            effect.effect, 0.0,
            "V1/V2 死通路在闭环研究对象里的效应必须恰好为零：{:?}",
            effect
        );
    }
    assert!(
        capture_placebo_violations(capture, model).is_empty(),
        "闭环研究的捕获自检必须零违例：{:?}",
        capture_placebo_violations(capture, model)
    );
    // 闭环自检必须包含「捕获携带安慰剂结构」这一条。
    assert!(
        closed_loop_violations(&report).is_empty(),
        "闭环自检必须零违例：{:?}",
        closed_loop_violations(&report)
    );
}
