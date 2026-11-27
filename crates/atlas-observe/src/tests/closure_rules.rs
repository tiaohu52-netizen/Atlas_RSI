//! 图闭包与旁路规则：孤儿主值、合法 sink、单节点豁免、规则常量稳定性。

use serde_json::json;

use super::*;
use crate::closure::{
    closure_violations, RULE_COST, RULE_LEVEL, RULE_ORPHAN, RULE_SAMPLING, RULE_STATE,
    RULE_TARGET, RULE_TRANSFORM,
};
use crate::plan::PortKind;

#[test]
fn orphan_primary_without_consumer_is_reported() {
    let plan = two_node_plan(primary("ratio", Unit::Ratio), false);
    let violations = closure_violations(&plan);
    assert_eq!(violations.len(), 2, "{violations:#?}");
    let subjects: Vec<&str> = violations.iter().map(|item| item.subject.as_str()).collect();
    assert!(subjects.contains(&"upstream#stats"));
    assert!(subjects.contains(&"downstream#ratio"));
    assert!(violations.iter().all(|item| item.rule == RULE_ORPHAN));
    assert!(violations.iter().all(|item| item.message.contains("阈值")));
    assert!(violations
        .iter()
        .all(|item| item.message.contains("side / event / artifact")));
    assert!(violations[0]
        .to_string()
        .starts_with("[observe.orphan_value] upstream#stats: "));
}

#[test]
fn wired_primary_is_not_orphan() {
    let plan = two_node_plan(primary("ratio", Unit::Ratio), true);
    let violations = closure_violations(&plan);
    assert_eq!(violations.len(), 1, "{violations:#?}");
    assert_eq!(violations[0].subject, "downstream#ratio");
    // 登记为最终输出后不再报。
    let mut plan = plan;
    plan.meta
        .insert("primary_outputs".to_string(), json!(["downstream#ratio"]));
    assert!(closure_violations(&plan).is_empty());
    // `node:port` 写法同样认。
    plan.meta
        .insert("primary_outputs".to_string(), json!(["downstream:ratio"]));
    assert!(closure_violations(&plan).is_empty());
}

#[test]
fn side_event_artifact_are_legal_sinks() {
    for kind in [PortKind::Side, PortKind::Event, PortKind::Artifact] {
        let mut plan = two_node_plan(primary("ratio", Unit::Ratio), true);
        plan.nodes[1].outputs = vec![ObservationPort::sink("sink", kind.clone())];
        let violations = closure_violations(&plan);
        assert!(
            violations.is_empty(),
            "kind `{}` 是合法 sink，不应报孤儿：{violations:#?}",
            kind.as_str()
        );
    }
    // 未知种类也不猜。
    let mut plan = two_node_plan(primary("ratio", Unit::Ratio), false);
    plan.nodes[1].outputs = vec![ObservationPort::sink("sink", PortKind::from_name("x"))];
    let violations = closure_violations(&plan);
    // 只剩 upstream 未接线。
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].subject, "upstream#stats");
}

#[test]
fn single_node_plan_delivers_its_primary() {
    let plan = minimal_plan();
    assert!(closure_violations(&plan).is_empty());
}

#[test]
fn empty_output_arg_links_unique_port() {
    let mut plan = two_node_plan(primary("ratio", Unit::Ratio), false);
    // 以空 output 引用唯一端口。
    plan.nodes[1].args.push(NodeArg {
        port: "x".to_string(),
        input: None,
        node: Some("upstream".to_string()),
        object: None,
        output: String::new(),
        meta: Map::new(),
    });
    plan.meta
        .insert("primary_outputs".to_string(), json!(["downstream"]));
    assert!(closure_violations(&plan).is_empty());
    // 多端口节点时，空 output 不再命中 → upstream#stats 变孤儿（aux 是合法 sink）。
    plan.nodes[0]
        .outputs
        .push(ObservationPort::sink("aux", PortKind::Side));
    let violations = closure_violations(&plan);
    assert_eq!(violations.len(), 1, "{violations:#?}");
    assert_eq!(violations[0].subject, "upstream#stats");
    // 第二个 primary 端口也只能靠登记或下游引用存活。
    plan.nodes[0].outputs.pop();
    plan.nodes[0].outputs.push(primary("aux", Unit::Norm));
    let violations = closure_violations(&plan);
    assert_eq!(violations.len(), 2, "{violations:#?}");
    assert_eq!(violations[0].subject, "upstream#stats");
    assert_eq!(violations[1].subject, "upstream#aux");
}

#[test]
fn rule_constants_are_stable() {
    assert_eq!(RULE_ORPHAN, "observe.orphan_value");
    assert_eq!(RULE_LEVEL, "observe.level");
    assert_eq!(RULE_TARGET, "observe.target");
    assert_eq!(RULE_SAMPLING, "observe.sampling");
    assert_eq!(RULE_STATE, "observe.state");
    assert_eq!(RULE_COST, "observe.cost");
    assert_eq!(RULE_TRANSFORM, "observe.transform");
}
