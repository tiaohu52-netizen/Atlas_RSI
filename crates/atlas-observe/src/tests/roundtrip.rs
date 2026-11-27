//! wire 往返：JSON 默认值、开放词表、未知端口种类。

use serde_json::json;

use super::*;
use crate::closure::closure_violations;
use crate::observation::{Observation, ObservationStatus};
use crate::plan::{
    CapturePolicy, ObservationMode, ObservationPhase, PortKind, RecordProgress,
};
use crate::{SCHEMA_OBSERVATION, SCHEMA_OBSERVATION_GRAPH};

#[test]
fn plan_round_trips_through_json_with_defaults() {
    let value = json!({
        "schema": SCHEMA_OBSERVATION_GRAPH,
        "id": "plan-1",
        "model": "model-1",
        "nodes": [
            {
                "id": "attn_norm",
                "op": "observe.activation_norm",
                "level": "l1",
                "target": {"kind": "module", "value": "blocks.0.attn", "port": "out"},
                "outputs": [
                    {"name": "stats",
                     "identity": {"unit": "norm", "estimator": "observe.activation_norm"}}
                ]
            }
        ],
        "provenance": {"authored_by": "test", "reason": "检查注意力范数"},
        "meta": {"primary_outputs": ["attn_norm"]}
    });
    let plan: ObservationPlan = serde_json::from_value(value.clone()).unwrap();
    // 默认值：observe / forward / stats_only / 1 / 1。
    let node = &plan.nodes[0];
    assert_eq!(node.mode, ObservationMode::Observe);
    assert_eq!(node.phase, ObservationPhase::Forward);
    assert_eq!(node.capture, CapturePolicy::StatsOnly);
    assert_eq!((node.every, node.window), (1, 1));
    assert_eq!(node.outputs[0].kind, PortKind::Primary);
    assert!(plan.violations().is_empty(), "{:#?}", plan.violations());
    let back = serde_json::to_value(&plan).unwrap();
    assert_eq!(back["nodes"][0]["target"]["port"], "out");
    assert_eq!(back["schema"], SCHEMA_OBSERVATION_GRAPH);
}

#[test]
fn observation_round_trips_through_json_with_defaults() {
    let value = json!({
        "schema": SCHEMA_OBSERVATION,
        "id": "obs-1",
        "plan": "plan-1",
        "events": [
            {
                "node": "attn_norm",
                "op": "observe.activation_norm",
                "level": "l1",
                "port": "stats",
                "status": "ok",
                "value": {"norm": 2.5},
                "unit": "norm",
                "provenance": {"target": "module:blocks.0.attn#out"}
            }
        ],
        "provenance": {"evaluator": "python-observer", "elapsed_ms": 12,
                       "nodes_total": 1, "nodes_reported": 1}
    });
    let observation: Observation = serde_json::from_value(value).unwrap();
    let record = &observation.events[0];
    assert_eq!(record.kind, PortKind::Primary);
    assert_eq!(record.sample_count, 0);
    assert_eq!(record.provenance.progress, RecordProgress::Done);
    assert_eq!(record.provenance.phase, ObservationPhase::Forward);
    assert!(record.window.is_none());
    // 计划里节点没有 target，但记录回填了 target → 违规。
    let mut plan = minimal_plan();
    plan.nodes[0].target = None;
    plan.nodes[0].level = atlas_compute::Level::L2;
    assert_has_code(&observation.violations(&plan), "observe.reference");

    plan.nodes[0].target = Some(NodeTarget::new("module", "blocks.0.attn"));
    plan.nodes[0].level = atlas_compute::Level::L1;
    assert!(
        observation.violations(&plan).is_empty(),
        "{:#?}",
        observation.violations(&plan)
    );
}

#[test]
fn open_enums_preserve_unknown_names_on_the_wire() {
    let mode = ObservationMode::from_name("rewrite_in_place");
    assert!(mode.is_open());
    assert_eq!(serde_json::to_value(&mode).unwrap(), json!("rewrite_in_place"));
    let capture = CapturePolicy::from_name("nvme_offload");
    assert_eq!(capture.as_str(), "nvme_offload");
    let status = ObservationStatus::from_name("degraded");
    assert!(status.is_open());
    assert!(ObservationStatus::from_name("pending")
        .clone()
        .is_known());
    // 开放词表一律是裸字符串。
    let schema = serde_json::to_value(schemars::schema_for!(RecordProgress)).unwrap();
    assert!(schema.to_string().contains("\"string\""));
}

#[test]
fn unknown_port_kind_is_not_judged_orphan() {
    let mut plan = minimal_plan();
    plan.nodes.push(ObservationNode::l1(
        "other",
        "observe.other",
        NodeTarget::new("module", "blocks.1"),
        ObservationPort::sink("stats", PortKind::from_name("histogram")),
    ));
    // 未知种类不判孤儿；attn_norm 的 primary 仍需登记或接线。
    plan.meta
        .insert("primary_outputs".to_string(), json!(["attn_norm"]));
    assert!(closure_violations(&plan).is_empty());
}
