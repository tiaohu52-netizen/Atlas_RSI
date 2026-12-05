//! 实验记录：序列化形状与调度器写入的 why / 证据。

use atlas_core::Digest;
use serde_json::{json, Value as JsonValue};

use crate::{
    Budget, Cost, Evidence, ExperimentRecord, FactorValue, HypothesisPoint, Scheduler,
    SchedulerConfig, ENGINE_VERSION,
};

use super::fixtures::{base_request, outcome, sample_space, text};

// -----------------------------------------------------------------------
// 实验记录
// -----------------------------------------------------------------------

#[test]
fn experiment_record_round_trip() {
    let mut point = HypothesisPoint::new();
    point.set("adapter", text("lora.s2000"));
    point.set("base_bits", FactorValue::Int(4));
    let record = ExperimentRecord::new(
        "exp-0007",
        point.clone(),
        vec!["bf16".to_string(), "q4".to_string()],
        Evidence {
            snapshot_digests: vec![Digest("aa".to_string())],
            deltas: Vec::new(),
        },
        "信息增益最高：base_bits 的方差最大",
        Cost {
            gpu_sec: 812,
            rows: 32,
        },
        "2026-10-21T13:00:00+0800",
    );
    let json_text = serde_json::to_string(&record).expect("应能序列化");
    let back: ExperimentRecord = serde_json::from_str(&json_text).expect("应能反序列化");
    assert_eq!(back, record);
    let value: JsonValue = serde_json::from_str(&json_text).expect("应是合法 JSON");
    assert_eq!(value["id"], json!("exp-0007"));
    assert_eq!(value["hypothesis"]["adapter"], json!("lora.s2000"));
    assert_eq!(value["hypothesis"]["base_bits"], json!(4));
    assert_eq!(value["protocol"], json!("atlas.protocol/1"));
    assert_eq!(value["cost"]["gpu_sec"], json!(812));
    assert_eq!(value["engine_version"], json!(ENGINE_VERSION));
}

#[test]
fn scheduler_records_why_and_evidence() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::new(4),
        SchedulerConfig::default(),
        base_request(),
    );
    let next = scheduler
        .next_experiment()
        .expect("规划应成功")
        .expect("应有计划");
    assert!(next.why.contains("基线"), "第一步应是基线：{}", next.why);
    let mut result = outcome(1.0);
    result.snapshot_digests = vec![Digest("bb".to_string())];
    result.deltas = vec![Digest("cc".to_string())];
    let record = scheduler.record(result).expect("记录应成功");
    assert_eq!(record.id, next.id);
    assert_eq!(record.why, next.why);
    assert_eq!(record.evidence.snapshot_digests.len(), 1);
    assert_eq!(record.evidence.deltas.len(), 1);
    assert_eq!(record.step, Some(1));
    assert!(record.request.is_some(), "记录里必须有请求才能回放");
    assert!(record.primitives.is_some());
}

