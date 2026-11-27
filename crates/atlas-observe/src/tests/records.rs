//! 记录与产物校验：记录字段、观测指向、state 回填、provenance、流式状态。

use atlas_compute::Level;
use serde_json::json;

use super::*;
use crate::observation::{Observation, RecordProvenance, Window};
use crate::plan::{PortKind, StateSpec};
use crate::stream::StreamState;

#[test]
fn ok_record_needs_value_and_unit() {
    let record = ObservationRecord::new("n", "p", atlas_backend::BackendStatus::Ok);
    let texts: Vec<String> = record.violations().iter().map(|item| item.render()).collect();
    assert!(texts.iter().any(|text| text.contains("没有 value")));
    let mut record = ObservationRecord::new("n", "p", atlas_backend::BackendStatus::Ok);
    record.value = Some(json!(1.0));
    let texts: Vec<String> = record.violations().iter().map(|item| item.render()).collect();
    assert!(texts.iter().any(|text| text.contains("没有 unit")));
    // event 端口允许没有值。
    let mut event = ObservationRecord::new("n", "p", atlas_backend::BackendStatus::Ok);
    event.kind = PortKind::Event;
    assert!(event.violations().is_empty());
}

#[test]
fn non_ok_record_needs_reason_and_forbids_value() {
    let mut record = ObservationRecord::new("n", "p", atlas_backend::BackendStatus::Missing);
    let texts: Vec<String> = record.violations().iter().map(|item| item.render()).collect();
    assert!(texts.iter().any(|text| text.contains("没有 reason")));
    record.reason = Some("没有".to_string());
    record.value = Some(json!(0));
    let texts: Vec<String> = record.violations().iter().map(|item| item.render()).collect();
    assert!(texts.iter().any(|text| text.contains("却带 value")));
}

#[test]
fn window_and_cost_are_validated() {
    let mut record = ok_record("n", "p");
    record.window = Some(Window { start: 4, end: 4 });
    record.cost = Some(-1.0);
    let texts: Vec<String> = record.violations().iter().map(|item| item.render()).collect();
    assert!(texts.iter().any(|text| text.contains("start < end")));
    assert!(texts.iter().any(|text| text.contains("实际成本")));
    record.window = Some(Window { start: 0, end: 4 });
    assert!(record.window.unwrap().is_valid());
    assert_eq!(record.window.unwrap().len(), 4);
    let reversed = Window { start: 2, end: 1 };
    assert!(!reversed.is_valid());
    let empty = Window { start: 2, end: 2 };
    assert!(empty.is_empty());
}

#[test]
fn observation_must_point_back_to_plan_nodes_and_ports() {
    let plan = minimal_plan();
    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(ok_record("ghost", "stats"));
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("不在计划")));

    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(ok_record("attn_norm", "nope"));
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("不在节点")));

    let mut observation = Observation::empty("obs-1", "plan-1");
    let mut wrong_kind = ok_record("attn_norm", "stats");
    wrong_kind.kind = PortKind::Side;
    observation.events.push(wrong_kind);
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("种类必须与计划一致")));

    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.provenance.cost_actual = Some(-2.0);
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("cost_actual")));

    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.schema = "atlas.observation/2".to_string();
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("atlas.observation/1")));

    let observation = Observation::empty("obs-1", "other");
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("计划 id")));
}

#[test]
fn duplicate_terminal_records_are_reported_but_samples_are_not() {
    let plan = minimal_plan();
    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(ok_record("attn_norm", "stats"));
    observation.events.push(ok_record("attn_norm", "stats"));
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("重复")));

    // 两条 running 样本不算重复（中间态不带结论）。
    let mut observation = Observation::empty("obs-1", "plan-1");
    let first = ObservationRecord::new(
        "attn_norm",
        "stats",
        atlas_backend::BackendStatus::Ok,
    )
    .with_progress(crate::plan::RecordProgress::Running);
    observation.events.push(first.clone());
    observation.events.push(first);
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(!texts.iter().any(|text| text.contains("重复")), "{texts:#?}");
}

#[test]
fn state_backfill_is_required_when_plan_declares_state() {
    let mut plan = minimal_plan();
    plan.nodes[0].state = Some(StateSpec {
        id: "kv".to_string(),
        dtype: "f16".to_string(),
        shape: vec![8],
        version: 0,
        checkpoint: true,
        meta: serde_json::Map::new(),
    });
    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(ok_record("attn_norm", "stats"));
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("state_version")));
    assert!(texts.iter().any(|text| text.contains("freshness")));

    // 用 StreamState 回填后合法。
    let mut state = StreamState::new("kv", 0, Some("cuda:0/f16".to_string()));
    state.advance(3).unwrap();
    let digest = state.checkpoint_now().unwrap();
    let (version, freshness) = state.record_stamp();
    let mut record = ok_record("attn_norm", "stats");
    record.state_version = Some(version);
    record.freshness = Some(freshness);
    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(record);
    assert!(
        observation.violations(&plan).is_empty(),
        "{:#?}",
        observation.violations(&plan)
    );
    assert_eq!(digest.len(), 64);
}

#[test]
fn provenance_target_requires_plan_target() {
    let mut plan = minimal_plan();
    plan.nodes[0].target = None;
    plan.nodes[0].level = Level::L2;
    let mut record = ok_record("attn_norm", "stats");
    record.provenance = RecordProvenance {
        target: "module:blocks.0.attn".to_string(),
        ..RecordProvenance::default()
    };
    let mut observation = Observation::empty("obs-1", "plan-1");
    observation.events.push(record);
    let texts: Vec<String> = observation
        .violations(&plan)
        .iter()
        .map(|item| item.render())
        .collect();
    assert!(texts.iter().any(|text| text.contains("凭空发明")));
}

#[test]
fn stream_state_advances_and_digests_deterministically() {
    let mut state = StreamState::new("attn.residual", 0, None);
    assert_eq!(state.offset, 0);
    assert!(state.checkpoint.is_none());
    let before = state.checkpoint_digest();
    assert_eq!(before.len(), 64);
    assert_eq!(before, StreamState::new("attn.residual", 0, None).checkpoint_digest());
    state.advance(5).unwrap();
    assert_eq!(state.offset, 5);
    let after = state.checkpoint_digest();
    assert_ne!(before, after);
    // 同样的推进 → 同样的摘要（可复现）。
    let mut twin = StreamState::new("attn.residual", 0, None);
    twin.advance(5).unwrap();
    assert_eq!(twin.checkpoint_digest(), after);
}

#[test]
fn stream_state_salt_separates_replicas() {
    let mut a = StreamState::new("kv", 1, Some("cuda:0".to_string()));
    let mut b = StreamState::new("kv", 1, Some("cuda:1".to_string()));
    a.advance(2).unwrap();
    b.advance(2).unwrap();
    assert_ne!(a.checkpoint_digest(), b.checkpoint_digest());
    // 摘要不因 checkpoint 字段而变。
    let before = a.checkpoint_digest();
    a.checkpoint_now().unwrap();
    assert_ne!(a.checkpoint_digest(), before); // 版本 +1
    assert_eq!(a.checkpoint.as_deref(), Some(a.checkpoint_digest().as_str()));
    assert!(a.violations().is_empty());
}

#[test]
fn stream_state_rejects_overflow_without_mutation() {
    let mut state = StreamState::new("s", 0, None);
    state.advance(u64::MAX).unwrap();
    assert!(state.advance(1).is_err());
    assert_eq!(state.offset, u64::MAX);

    let mut state = StreamState::new("s", u64::MAX, None);
    assert!(state.checkpoint_now().is_err());
    assert_eq!(state.version, u64::MAX);
}

#[test]
fn stream_state_validates_checkpoint_format() {
    let mut state = StreamState::new("s", 0, None);
    state.checkpoint = Some("not-a-digest".to_string());
    assert!(!state.violations().is_empty());
    state.checkpoint = Some("A".repeat(64));
    assert!(!state.violations().is_empty(), "大写十六进制不接受");
    state.checkpoint = Some("a".repeat(64));
    assert!(state.violations().is_empty());
    let mut state = StreamState::new("", 0, None);
    assert!(!state.violations().is_empty());
}

#[test]
fn stream_state_round_trips_through_json() {
    let mut state = StreamState::new("kv", 3, Some("mps/f32".to_string()));
    state.advance(1).unwrap();
    state.checkpoint_now().unwrap();
    let text = serde_json::to_string(&state).unwrap();
    let back: StreamState = serde_json::from_str(&text).unwrap();
    assert_eq!(back, state);
}

#[test]
fn violation_rendering_includes_code_and_subject() {
    let plan = minimal_plan();
    let violation = crate::Violation::new(
        crate::closure::RULE_LEVEL,
        "nodes[0]",
        "阈值 ≥ 1；请修",
    );
    assert_eq!(violation.render(), "[observe.level] nodes[0]: 阈值 ≥ 1；请修");
    assert_eq!(violation.to_string(), violation.render());
    assert!(plan.violation_messages().is_empty());
    let mut observation = Observation::empty("obs", "plan-1");
    observation.events.push(ok_record("attn_norm", "stats"));
    assert!(observation.violation_messages(&plan).is_empty());
}

#[test]
fn error_helper_joins_violations() {
    let mut plan = minimal_plan();
    plan.id = String::new();
    let messages = plan.violation_messages();
    let error = crate::ObserveError::from_violations(&messages);
    assert!(error.to_string().contains("plan.id"));
}
