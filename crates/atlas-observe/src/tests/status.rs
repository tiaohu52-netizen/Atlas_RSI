//! 状态推导：progress 默认值、`status_of` 的优先级与覆盖度。

use atlas_backend::BackendStatus;
use serde_json::json;

use super::*;
use crate::observation::ObservationStatus;
use crate::plan::{CapturePolicy, ObservationPhase, RecordProgress};

#[test]
fn progress_fields_have_wire_defaults() {
    // 老产物没有 progress / phase / capture：默认 done / forward / stats_only。
    let record: ObservationRecord = serde_json::from_value(json!({
        "node": "n", "port": "p", "status": "ok", "value": 1.0, "unit": "scalar"
    }))
    .unwrap();
    assert!(record.is_terminal());
    assert_eq!(record.provenance.phase, ObservationPhase::Forward);
    assert_eq!(record.provenance.capture, CapturePolicy::StatsOnly);
    let back = serde_json::to_value(&record).unwrap();
    assert_eq!(back["provenance"]["progress"], "done");
}

#[test]
fn status_ok_when_every_node_reports_ok() {
    let plan = minimal_plan();
    let records = vec![ok_record("attn_norm", "stats")];
    assert_eq!(plan.status_of(&records), ObservationStatus::Ok);
    // 记录里的 port 留空、节点唯一端口 → 也算覆盖。
    let mut record = ok_record("attn_norm", "");
    record.port = String::new();
    assert_eq!(plan.status_of(&[record]), ObservationStatus::Ok);
    assert!(ObservationStatus::Ok.is_terminal());
}

#[test]
fn status_pending_and_running_never_collapse_to_missing() {
    let plan = minimal_plan();
    let pending = ok_record("attn_norm", "stats").with_progress(RecordProgress::Pending);
    assert_eq!(plan.status_of(&[pending.clone()]), ObservationStatus::Pending);
    let running = ok_record("attn_norm", "stats").with_progress(RecordProgress::Running);
    assert_eq!(plan.status_of(&[running.clone()]), ObservationStatus::Running);
    // 没有任何记录也不算 missing：计划还没开始。
    assert_eq!(plan.status_of(&[]), ObservationStatus::Missing);

    // running 优先于 pending。
    let status = plan.status_of(&[pending, running]);
    assert_eq!(status, ObservationStatus::Running);
    assert!(!status.is_terminal());
}

#[test]
fn status_missing_when_all_nodes_report_missing() {
    let plan = minimal_plan();
    let record = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::Missing,
        "模型没有这个模块",
    );
    assert_eq!(plan.status_of(&[record]), ObservationStatus::Missing);
    // 老产物没有 progress 字段时默认 done。
    let json = json!({
        "node": "attn_norm", "port": "stats", "status": "missing",
        "reason": "没有"
    });
    let record: ObservationRecord = serde_json::from_value(json).unwrap();
    assert_eq!(plan.status_of(&[record]), ObservationStatus::Missing);
}

#[test]
fn status_undetermined_and_needs_backend_and_error() {
    let plan = minimal_plan();
    let undetermined = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::Undetermined,
        "缺参照",
    );
    assert_eq!(plan.status_of(&[undetermined]), ObservationStatus::Undetermined);

    let needs = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::NeedsBackend,
        "没有 readout 后端",
    );
    assert_eq!(plan.status_of(&[needs]), ObservationStatus::NeedsBackend);

    let error = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::Error,
        "NaN",
    );
    assert_eq!(plan.status_of(&[error]), ObservationStatus::Error);

    // pending 优先于 error：还在流的不能先判死。
    let error = ObservationRecord::failed("attn_norm", "stats", BackendStatus::Error, "NaN");
    let pending = ok_record("attn_norm", "stats").with_progress(RecordProgress::Pending);
    assert_eq!(plan.status_of(&[error, pending]), ObservationStatus::Pending);
}

#[test]
fn status_dropped_wins_over_needs_backend() {
    let plan = minimal_plan();
    let dropped = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::Missing,
        "预算不足",
    )
    .with_progress(RecordProgress::Dropped);
    let needs = ObservationRecord::new("attn_norm", "stats", BackendStatus::NeedsBackend);
    assert_eq!(plan.status_of(&[dropped, needs]), ObservationStatus::Dropped);
}

#[test]
fn status_partial_when_mixed_or_uncovered() {
    let plan = minimal_plan();
    let ok = ok_record("attn_norm", "stats");
    let undetermined = ObservationRecord::failed(
        "attn_norm",
        "stats",
        BackendStatus::Undetermined,
        "缺参照",
    );
    assert_eq!(plan.status_of(&[ok.clone(), undetermined]), ObservationStatus::Partial);

    // 两个节点只报了一个 ok → partial。
    let mut plan = minimal_plan();
    plan.nodes.push(ObservationNode::l1(
        "mlp_norm",
        "observe.activation_norm",
        NodeTarget::new("module", "blocks.0.mlp"),
        primary("stats", Unit::Norm),
    ));
    assert_eq!(plan.status_of(&[ok]), ObservationStatus::Partial);

    // 位置对不上计划的记录不算覆盖。
    let plan_one = minimal_plan();
    let ghost = ok_record("ghost", "stats");
    assert_eq!(plan_one.status_of(&[ghost]), ObservationStatus::Partial);
}

#[test]
fn status_error_when_plan_itself_is_invalid() {
    let mut plan = minimal_plan();
    plan.id = String::new();
    assert_eq!(
        plan.status_of(&[ok_record("attn_norm", "stats")]),
        ObservationStatus::Error
    );
}

#[test]
fn status_missing_for_empty_plan_and_no_records() {
    let plan = ObservationPlan::empty("empty");
    assert_eq!(plan.status_of(&[]), ObservationStatus::Missing);
}
