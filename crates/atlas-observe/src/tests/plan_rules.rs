//! 计划结构校验：schema / id / 级别 / transform / 端口 / 采样 / 状态 / 成本。

use atlas_compute::Level;
use serde_json::Map;

use super::*;
use crate::closure::{RULE_COST, RULE_LEVEL, RULE_SAMPLING, RULE_STATE, RULE_TARGET, RULE_TRANSFORM};
use crate::observation::ObservationStatus;
use crate::plan::{
    CapturePolicy, CostSpec, ObservationMode, ObservationPhase, PortKind, SamplingPolicy,
    StateSpec,
};

#[test]
fn schema_version_and_duplicate_ids_are_violations() {
    let mut plan = minimal_plan();
    plan.schema = "atlas.observation_graph/2".to_string();
    plan.nodes.push(plan.nodes[0].clone());
    let violations = plan.violations();
    assert_has_code(&violations, "schema.unsupported");
    assert_has_code(&violations, "observe.id");
    let plan = plan.clone();
    assert_eq!(plan.status_of(&[]), ObservationStatus::Error);
}

#[test]
fn empty_plan_id_and_node_op_are_violations() {
    let mut plan = ObservationPlan::empty("");
    plan.nodes.push(ObservationNode::l1(
        "",
        " ",
        NodeTarget::new("module", "m"),
        primary("stats", Unit::Norm),
    ));
    let violations = plan.violations();
    assert_has_code(&violations, "observe.id");
    assert_has_code(&violations, RULE_TARGET);
}

#[test]
fn model_may_be_absent_but_not_empty() {
    let mut plan = minimal_plan();
    plan.model = None;
    assert!(plan.violations().is_empty());
    plan.model = Some("  ".to_string());
    assert_has_code(&plan.violations(), "observe.id");
}

#[test]
fn l2_must_be_offline_and_l1_must_touch_a_target() {
    let mut plan = minimal_plan();
    let mut derived = plan.nodes[0].clone();
    derived.id = "derived".to_string();
    derived.level = Level::L2;
    plan.nodes.push(derived);
    let violations = plan.violations();
    assert_has_code(&violations, RULE_LEVEL);
    assert!(violations
        .iter()
        .any(|item| item.message.contains("声明 L2 却带 target")));

    let mut plan = minimal_plan();
    plan.nodes[0].target = None;
    let violations = plan.violations();
    assert_has_code(&violations, RULE_LEVEL);
    assert!(violations
        .iter()
        .any(|item| item.message.contains("声明 L1 却没有 target")));

    // L2 在 backward 阶段也算违规（即使没有 target）。
    let mut plan = ObservationPlan::empty("p");
    let mut node = ObservationNode::l1(
        "derived",
        "observe.delta",
        NodeTarget::new("module", "x"),
        primary("stats", Unit::Ratio),
    );
    node.level = Level::L2;
    node.target = None;
    node.phase = ObservationPhase::Backward;
    plan.nodes.push(node);
    let violations = plan.violations();
    assert_has_code(&violations, RULE_LEVEL);
    assert!(violations
        .iter()
        .any(|item| item.message.contains("backward 阶段")));
}

#[test]
fn retain_graph_only_in_backward_or_step() {
    let mut plan = minimal_plan();
    plan.nodes[0].capture = CapturePolicy::RetainGraph;
    assert_has_code(&plan.violations(), RULE_STATE);
    plan.nodes[0].phase = ObservationPhase::Backward;
    // 记录里的 capture 与 phase 无关；计划本身合法。
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());
    plan.nodes[0].phase = ObservationPhase::Step;
    assert!(plan.violations().is_empty());
}

#[test]
fn transform_rules() {
    let mut plan = minimal_plan();
    let node = &mut plan.nodes[0];
    node.mode = ObservationMode::Transform;
    node.target = None;
    node.phase = ObservationPhase::Backward;
    node.state = Some(StateSpec {
        id: "s".to_string(),
        dtype: String::new(),
        shape: vec![4],
        version: 0,
        checkpoint: false,
        meta: Map::new(),
    });
    let violations = plan.violations();
    assert_has_code(&violations, RULE_TRANSFORM);
    assert!(violations
        .iter()
        .any(|item| item.message.contains("没有 target")));
    assert!(violations
        .iter()
        .any(|item| item.message.contains("pre, forward")));
    assert!(violations
        .iter()
        .any(|item| item.message.contains("不得写流式状态")));

    // transform 在 pre 阶段、有 target、无 state → 合法。
    let mut plan = minimal_plan();
    plan.nodes[0].mode = ObservationMode::Transform;
    plan.nodes[0].phase = ObservationPhase::Pre;
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());

    // transform 不得声明 state 输出端口。
    let mut plan = minimal_plan();
    plan.nodes[0].mode = ObservationMode::Transform;
    plan.nodes[0].outputs = vec![ObservationPort::new(
        "state",
        identity(Unit::Scalar, Some("state")),
    )];
    assert_has_code(&plan.violations(), RULE_TRANSFORM);
}

#[test]
fn outputs_must_be_non_empty_and_unique() {
    let mut plan = minimal_plan();
    plan.nodes[0].outputs.clear();
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.render().contains(".outputs")));

    let mut plan = minimal_plan();
    plan.nodes[0].outputs.push(primary("stats", Unit::Norm));
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.message.contains("重复")));
}

#[test]
fn primary_port_needs_identity_and_event_ports_need_scalar() {
    let mut plan = minimal_plan();
    plan.nodes[0].outputs[0].identity = None;
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.message.contains("必须带身份")));

    // event 端口带量纲单位 → 违规。
    let mut plan = minimal_plan();
    let mut event = ObservationPort::sink("spike", PortKind::Event);
    event.identity = Some(identity(Unit::Nll, None));
    plan.nodes[0].outputs.push(event);
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.message.contains("不是测量量") && item.message.contains("scalar")));

    // event / artifact 不带 identity 是合法的。
    let mut plan = minimal_plan();
    plan.nodes[0]
        .outputs
        .push(ObservationPort::sink("spike", PortKind::Event));
    plan.nodes[0]
        .outputs
        .push(ObservationPort::sink("dump", PortKind::Artifact));
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());

    // event 端口声明 scalar 单位也合法。
    let mut plan = minimal_plan();
    let mut event = ObservationPort::sink("spike", PortKind::Event);
    event.identity = Some(identity(Unit::Scalar, None));
    plan.nodes[0].outputs.push(event);
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());

    // 未知单位（开放词表）在 event 端口上同样被拒（无法证明无量纲）。
    let mut plan = minimal_plan();
    let mut event = ObservationPort::sink("spike", PortKind::Event);
    event.identity = Some(identity(Unit::from_name("bits_per_token"), None));
    plan.nodes[0].outputs.push(event);
    assert_has_code(&plan.violations(), RULE_TARGET);
}

#[test]
fn sampling_every_window_and_count_thresholds() {
    let mut plan = minimal_plan();
    {
        let node = &mut plan.nodes[0];
        node.every = 0;
        node.window = 0;
        node.sampling = Some(SamplingPolicy::counters("uniform", 0));
    }
    let violations = plan.violations();
    assert!(violations
        .iter()
        .filter(|item| item.code == RULE_SAMPLING)
        .count()
        >= 3);
    assert!(violations.iter().all(|item| item.message.contains("阈值")));

    {
        let node = &mut plan.nodes[0];
        node.every = 2;
        node.window = 4;
        let mut sampling = SamplingPolicy::counters("reservoir", 8);
        sampling.method = " ".to_string();
        node.sampling = Some(sampling);
    }
    let violations = plan.violations();
    assert_has_code(&violations, RULE_SAMPLING);
    assert!(violations
        .iter()
        .any(|item| item.render().contains("sampling.method")));
}

#[test]
fn state_shape_must_be_declared() {
    let mut plan = minimal_plan();
    plan.nodes[0].state = Some(StateSpec {
        id: "kv".to_string(),
        dtype: "f16".to_string(),
        shape: vec![],
        version: 0,
        checkpoint: false,
        meta: Map::new(),
    });
    let violations = plan.violations();
    assert_has_code(&violations, RULE_STATE);
    assert!(violations
        .iter()
        .any(|item| item.render().contains("state.shape")));

    plan.nodes[0].state.as_mut().unwrap().shape = vec![1];
    plan.nodes[0].state.as_mut().unwrap().id = String::new();
    assert!(plan
        .violations()
        .iter()
        .any(|item| item.render().contains("state.id")));

    plan.nodes[0].state.as_mut().unwrap().id = "kv".to_string();
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());
}

#[test]
fn cost_must_be_non_negative_and_not_empty() {
    let mut plan = minimal_plan();
    plan.nodes[0].cost = Some(CostSpec {
        estimated: Some(-1.0),
        unit: "forward".to_string(),
        basis: "analytic".to_string(),
        budget: Some(-0.5),
        meta: Map::new(),
    });
    let violations = plan.violations();
    assert!(violations.iter().filter(|item| item.code == RULE_COST).count() >= 2);

    plan.nodes[0].cost = Some(CostSpec {
        estimated: None,
        unit: String::new(),
        basis: String::new(),
        budget: None,
        meta: Map::new(),
    });
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.message.contains("既无 estimated 也无 budget")));

    plan.nodes[0].cost = Some(CostSpec {
        estimated: Some(f64::NAN),
        unit: String::new(),
        basis: String::new(),
        budget: Some(10.0),
        meta: Map::new(),
    });
    assert_has_code(&plan.violations(), RULE_COST);

    plan.nodes[0].cost = Some(CostSpec::estimated(0.0));
    assert!(plan.violations().is_empty());

    plan.nodes[0].cost = None;
    assert!(plan.violations().is_empty());
}

#[test]
fn target_parse_and_locator() {
    let target = NodeTarget::parse("module:blocks.0.attn");
    assert_eq!(target.kind, "module");
    assert_eq!(target.value, "blocks.0.attn");
    assert_eq!(target.locator(), "module:blocks.0.attn");
    let target = NodeTarget::parse("blocks.0.attn");
    assert_eq!(target.kind, "module");
    assert_eq!(target.locator(), "module:blocks.0.attn");
    let target = NodeTarget::parse("role:residual_pre");
    assert_eq!(target.locator(), "role:residual_pre");
    // 未知寻址方式不吞掉原串。
    let target = NodeTarget::parse("slot:foo");
    assert_eq!(target.kind, "module");
    assert_eq!(target.value, "slot:foo");
    let mut target = NodeTarget::new("path", "layers[0].mlp");
    target.port = "weight".to_string();
    assert_eq!(target.locator(), "path:layers[0].mlp#weight");
    assert!(NodeTarget::new("role", "residual_pre").violations("t").is_empty());
    let bad = NodeTarget::new("", " ");
    assert_eq!(bad.violations("t").len(), 2);
    assert!(crate::is_known_target_kind("path"));
    assert!(!crate::is_known_target_kind("slot"));
}

#[test]
fn args_port_must_be_named() {
    let mut plan = minimal_plan();
    plan.nodes[0].args.push(NodeArg {
        port: String::new(),
        input: None,
        node: None,
        object: Some("model-1".to_string()),
        output: String::new(),
        meta: Map::new(),
    });
    let violations = plan.violations();
    assert!(violations
        .iter()
        .any(|item| item.message.contains("操作数必须有角色名")));
}
