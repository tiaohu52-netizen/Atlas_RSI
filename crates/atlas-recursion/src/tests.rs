//! 轮次核与契约校验的单元测试。

use std::collections::BTreeMap;

use atlas_capability::{
    capability_closure, CapabilityClosure, CapabilityClosureRequest, OperationPort, OperationSpec,
};
use serde_json::Map;

use crate::*;

fn axis(name: &str, declared: &[&str], observed: &[&str]) -> AxisState {
    AxisState {
        name: name.into(),
        declared: declared.iter().map(|value| value.to_string()).collect(),
        observed: observed.iter().map(|value| value.to_string()).collect(),
        weight: 1.0,
    }
}

fn spec(id: &str, axes: &[(&str, &str)], status: &str) -> SpecState {
    SpecState {
        spec_id: id.into(),
        spec_digest: format!("sha256:{}", "0".repeat(64)),
        axes: axes
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect::<BTreeMap<_, _>>(),
        status: status.into(),
    }
}

fn target(quantity: &str, required: &str, observed: &str, models: u64) -> TargetState {
    TargetState {
        quantity: quantity.into(),
        required_status: required.into(),
        observed_status: observed.into(),
        models,
    }
}

fn request(
    axes: Vec<AxisState>,
    population: Vec<SpecState>,
    candidates: Vec<SpecState>,
) -> RecursionRequest {
    RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: "test.rounds".into(),
        round: 1,
        prior_report: None,
        axes,
        targets: vec![target("metric", "recovered", "recovered", 2)],
        population,
        candidates,
        closure: None,
        scope: RecursionScope {
            kind: SCOPE_AXIS_COVERAGE.into(),
        },
        budget: RecursionBudget {
            max_actions: 16,
            max_new_specs: 8,
            max_measurements: 4,
        },
        meta: Map::new(),
    }
}

#[test]
fn greedy_casts_cover_declared_values_within_budget() {
    let req = request(
        vec![
            axis("depth", &["1", "2", "3"], &["1"]),
            axis("width", &["8", "16"], &["8"]),
        ],
        vec![spec("s0", &[("depth", "1"), ("width", "8")], "validated")],
        vec![
            spec("s1", &[("depth", "2"), ("width", "8")], "planned"),
            spec("s2", &[("depth", "2"), ("width", "16")], "planned"),
            spec("s3", &[("depth", "3"), ("width", "8")], "planned"),
        ],
    );
    let mut req = req;
    req.budget.max_new_specs = 2;
    let report = next_round(&req);
    assert!(!report.convergence.converged);
    // s2 覆盖两个未观测值，应先被选中；随后只剩 depth=3，选 s3。
    let casts: Vec<&str> = report
        .actions
        .iter()
        .filter(|action| action.kind == "cast_spec")
        .map(|action| action.subject.as_str())
        .collect();
    assert_eq!(casts, vec!["spec:s2", "spec:s3"]);
    let gained = report
        .actions
        .iter()
        .find(|action| action.subject == "spec:s2")
        .map(|action| action.expected_gain)
        .unwrap_or_default();
    assert!((gained - 2.0).abs() < 1e-12);
    assert!(
        recursion_violations(&report).is_empty(),
        "{:?}",
        recursion_violations(&report)
    );
}

#[test]
fn full_coverage_and_evidence_reach_the_fixed_point() {
    let req = request(
        vec![axis("depth", &["1", "2"], &["1", "2"])],
        vec![
            spec("s0", &[("depth", "1")], "validated"),
            spec("s1", &[("depth", "2")], "validated"),
        ],
        Vec::new(),
    );
    let report = next_round(&req);
    assert!(report.convergence.converged);
    assert!(report.gaps.is_empty());
    assert!(report.actions.is_empty());
    assert_eq!(report.convergence.uncovered_axis_values, 0);
    assert!(report.convergence.witness.contains("不动点"));
    assert!(recursion_violations(&report).is_empty());
}

#[test]
fn declared_value_without_candidate_escalates_to_producer_work() {
    let req = request(
        vec![axis("act", &["silu", "gelu"], &["silu"])],
        vec![spec("s0", &[("act", "silu")], "validated")],
        Vec::new(),
    );
    let report = next_round(&req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "axis_unreachable" && gap.subject == "axis:act=gelu"));
    let action = report
        .actions
        .iter()
        .find(|action| action.kind == "extend_producer")
        .expect("必须升级为可执行的生产者动作");
    assert_eq!(action.subject, "axis:act=gelu");
    assert!(!action.remedy.is_empty());
    assert!(recursion_violations(&report).is_empty());
}

#[test]
fn action_budget_truncation_is_named_not_hidden() {
    let mut req = request(
        vec![axis("depth", &["1", "2", "3", "4", "5"], &["1", "2", "3"])],
        vec![
            spec("s0", &[("depth", "1")], "validated"),
            spec("m1", &[("depth", "2")], "cast"),
            spec("m2", &[("depth", "3")], "cast"),
        ],
        vec![
            spec("c1", &[("depth", "4")], "planned"),
            spec("c2", &[("depth", "5")], "planned"),
        ],
    );
    // 4 条候选动作（2 测量 + 2 铸造），全局只允许 3 条。
    req.budget = RecursionBudget {
        max_actions: 3,
        max_new_specs: 2,
        max_measurements: 2,
    };
    let report = next_round(&req);
    assert_eq!(report.actions.len(), 3);
    assert_eq!(report.budget_used.actions, 3);
    assert!(report.gaps.iter().any(|gap| gap.kind == "action_budget"));
    assert!(!report.convergence.converged);
    let violations = recursion_violations(&report);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn unmeasured_specs_become_measure_actions() {
    let mut req = request(
        vec![axis("depth", &["1"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "cast")],
        Vec::new(),
    );
    req.budget.max_measurements = 3;
    let report = next_round(&req);
    assert!(report.gaps.iter().any(|gap| gap.kind == "measurement_gap"));
    assert_eq!(report.budget_used.measurements, 1);
    assert_eq!(report.actions[0].kind, "measure_spec");
    assert!(recursion_violations(&report).is_empty());
}

#[test]
fn closure_frontier_is_consumed_as_capability_gap() {
    let closure = capability_closure(&CapabilityClosureRequest {
        schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["l1.a".into()],
        operations: vec![OperationSpec {
            id: "t.next".into(),
            component: "test".into(),
            inputs: vec![OperationPort {
                role: "x".into(),
                schema: "l1.a".into(),
                required: true,
                value: None,
            }],
            constraints: Vec::new(),
            output_schema: "q1".into(),
            read_only: true,
            deterministic: true,
        }],
        // 深度 0：输入可用但输出被预算挡在前沿。
        max_depth: 0,
        max_nodes: 16,
    });
    let mut req = request(
        vec![axis("depth", &["1"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        Vec::new(),
    );
    req.closure = Some(closure);
    let report = next_round(&req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "closure_truncated" && gap.detail.contains("q1")));
    // 预算截断不是缺生产者边：只能排「重算闭包」，不得排「扩展生产者」。
    assert!(report
        .actions
        .iter()
        .all(|action| action.kind != "extend_capability"));
    assert!(report
        .actions
        .iter()
        .any(|action| action.kind == "refresh_closure"));
    assert!(recursion_violations(&report).is_empty());
}

fn closure_with(frontier: &[&str], budget: &[&str], missing: &[&str]) -> CapabilityClosure {
    CapabilityClosure {
        schema: atlas_capability::SCHEMA_CAPABILITY_CLOSURE.into(),
        request: CapabilityClosureRequest {
            schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
            available: Vec::new(),
            operations: Vec::new(),
            max_depth: 8,
            max_nodes: 1024,
        },
        inputs: Vec::new(),
        reachable: Vec::new(),
        truncated: !frontier.is_empty(),
        frontier: frontier.iter().map(|schema| schema.to_string()).collect(),
        budget_truncated: budget.iter().map(|schema| schema.to_string()).collect(),
        missing_producer: missing.iter().map(|schema| schema.to_string()).collect(),
        evaluations: 1,
        meta: Map::new(),
    }
}

#[test]
fn missing_producer_frontier_schedules_an_edge_not_a_budget_retry() {
    let mut req = request(
        vec![axis("depth", &["1"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        Vec::new(),
    );
    req.closure = Some(closure_with(&["q1"], &[], &["q1"]));
    let report = next_round(&req);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "capability_frontier" && gap.subject == "schema:q1"));
    assert!(report
        .actions
        .iter()
        .any(|action| action.kind == "extend_capability" && action.subject == "schema:q1"));
    assert!(report
        .actions
        .iter()
        .all(|action| action.kind != "refresh_closure"));
    assert!(recursion_violations(&report).is_empty());
}

#[test]
fn axis_coverage_witness_does_not_claim_candidates_are_empty() {
    let candidates: Vec<SpecState> = (0..2686)
        .map(|index| spec(&format!("c{index:04}"), &[("depth", "2")], "planned"))
        .collect();
    let mut req = request(
        vec![axis("depth", &["1"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        candidates,
    );
    req.scope.kind = SCOPE_AXIS_COVERAGE.into();
    let report = next_round(&req);
    assert!(report.convergence.converged, "{:?}", report.gaps);
    let witness = &report.convergence.witness;
    assert!(!witness.contains("候选为空"), "{witness}");
    assert!(witness.contains("候选仍有 2686 个"), "{witness}");
    assert!(witness.contains("不要求清零"), "{witness}");
    assert!(witness.contains("未提供能力闭包"), "{witness}");
    assert!(recursion_violations(&report).is_empty());
}

#[test]
fn replay_is_byte_stable_and_chainable() {
    let req = request(
        vec![axis("depth", &["1", "2"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        vec![spec("s1", &[("depth", "2")], "planned")],
    );
    let first = next_round(&req);
    let second = next_round(&req);
    assert_eq!(
        serde_json::to_string(&first).unwrap(),
        serde_json::to_string(&second).unwrap()
    );
    let mut next = req.clone();
    next.round = 2;
    next.prior_report = Some(first.report_digest.clone());
    let report = next_round(&next);
    assert!(recursion_violations(&first).is_empty());
    assert!(recursion_violations(&report).is_empty());
    assert!(report.request.prior_report.is_some());
}

#[test]
fn tampered_report_is_caught_by_replay() {
    let req = request(
        vec![axis("depth", &["1", "2"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        vec![spec("s1", &[("depth", "2")], "planned")],
    );
    let mut report = next_round(&req);
    report.actions.clear();
    report.budget_used.actions = 0;
    let violations = recursion_violations(&report);
    assert!(
        violations.iter().any(|text| text.contains("复算")),
        "{violations:?}"
    );
}

#[test]
fn observed_values_must_be_the_population_projection() {
    let mut req = request(
        vec![axis("depth", &["1", "2"], &["1", "2"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        Vec::new(),
    );
    req.round = 1;
    let mut report = next_round(&req);
    // 手工把观测补成两份（种群只有一份）后重新算摘要，仍必须被规则抓住。
    report.request.axes[0].observed = vec!["1".into(), "2".into()];
    report.request_digest =
        crate::contract::sha256_text(&crate::contract::canonical(&report.request));
    let violations = recursion_violations(&report);
    assert!(
        violations
            .iter()
            .any(|text| text.contains("observed 与种群不一致")),
        "{violations:?}"
    );
}

#[test]
fn exhaustive_scope_keeps_casting_after_axis_coverage() {
    let mut req = request(
        vec![axis("depth", &["1", "2"], &["1", "2"])],
        vec![
            spec("s0", &[("depth", "1")], "validated"),
            spec("s1", &[("depth", "2")], "validated"),
        ],
        vec![spec("s2", &[("depth", "1")], "planned")],
    );
    req.scope.kind = SCOPE_EXHAUSTIVE.into();
    let report = next_round(&req);
    assert!(!report.convergence.converged);
    assert!(report.gaps.iter().any(|gap| gap.kind == "spec_coverage"));
    let cast = report
        .actions
        .iter()
        .find(|action| action.kind == "cast_spec")
        .expect("穷举范围必须继续铸造");
    assert_eq!(cast.subject, "spec:s2");
    assert!(cast.expected_gain.abs() < 1e-12);
    assert!(
        recursion_violations(&report).is_empty(),
        "{:?}",
        recursion_violations(&report)
    );

    req.scope.kind = SCOPE_AXIS_COVERAGE.into();
    let slice = next_round(&req);
    assert!(slice.convergence.converged);
    assert!(slice.actions.is_empty());
    assert!(recursion_violations(&slice).is_empty());
}

#[test]
fn evidence_without_models_is_not_green() {
    let mut req = request(
        vec![axis("depth", &["1"], &["1"])],
        vec![spec("s0", &[("depth", "1")], "validated")],
        Vec::new(),
    );
    req.targets = vec![target("metric", "recovered", "recovered", 0)];
    let report = next_round(&req);
    assert!(!report.convergence.converged);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.kind == "evidence_gap" && gap.detail.contains("0")));
}
