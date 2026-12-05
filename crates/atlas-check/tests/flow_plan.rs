//! `atlas.plan/1` 在 `atlas check` 中的真实校验。
//!
//! 计划没有 Rust 生成的 JSON Schema，但 `atlas-flow` 有端口/引用/拓扑/预算检查。
//! 这些测试保证 `atlas check` 不再只贴一个披露项就放行：契约层未验证 ⇒ 整体不通过，
//! 同时 flow 的端口/引用/拓扑/预算校验必须真的执行。

use atlas_check::check_artifact;
use serde_json::{json, Value};

fn base_plan() -> Value {
    json!({
        "schema": "atlas.plan/1",
        "meta": {
            "title": "check flow test",
            "model": {"id": "m", "weight_hash": "abcdef0123456789"},
            "corpus": {"id": "c", "fingerprint": "abcdef0123456789"},
            "seed": 7,
            "budget": {"max_forward": 100}
        },
        "nodes": [
            {
                "id": "load",
                "op": "load_batches",
                "params": {"n_train": 4, "n_holdout": 2, "batch": 2, "seq_len": 32},
                "inputs": [],
                "outputs": [{"port": "dataset", "type": "Dataset"}],
                "cost": {"forward": 10},
                "status": "ready"
            },
            {
                "id": "measure",
                "op": "measure_metric",
                "params": {"expr": {"atom": "act", "module": "m0"}},
                "inputs": [{"node": "load", "port": "dataset"}],
                "outputs": [{"port": "metric", "type": "MetricSeries"}],
                "cost": {"forward": 20},
                "status": "ready"
            }
        ]
    })
}

fn entry<'a>(report: &'a atlas_check::CheckReport, name: &str) -> &'a atlas_check::CheckEntry {
    report
        .checks
        .iter()
        .find(|check| check.name == name)
        .unwrap_or_else(|| panic!("缺少检查项 {name}；实际：{:?}", report.checks))
}

#[test]
fn valid_plan_is_validated_not_just_recognized() {
    let report = check_artifact("legacy", &base_plan());
    // 契约层没有字段级判据 ⇒ 整体不能报通过；但 flow 的真实校验必须通过。
    assert!(!report.ok, "{:?}", report.checks);
    assert!(!entry(&report, "legacy:unverified").ok);
    assert!(entry(&report, "lint:flow.plan_valid").ok);
    assert_eq!(atlas_check::report_label(&report), "unverified");
}

#[test]
fn broken_plan_is_rejected_by_flow() {
    let mut plan = base_plan();
    plan["nodes"][1]["inputs"][0]["port"] = json!("missing_port");
    let report = check_artifact("legacy", &plan);
    assert!(!report.ok, "端口引用错误必须让闸门失败");
    let flow = entry(&report, "lint:flow.plan_valid");
    assert!(!flow.ok);
    assert!(!flow.details.is_empty());
    assert_eq!(
        atlas_check::report_label(&report),
        "fail",
        "真违例必须标成 fail，不能被 unverified 掩盖"
    );
}

#[test]
fn non_plan_legacy_does_not_get_plan_checks() {
    let artifact = json!({"schema": "atlas.h_reach_probe/1", "rows": []});
    let report = check_artifact("legacy", &artifact);
    assert!(
        report
            .checks
            .iter()
            .all(|check| check.name != "lint:flow.plan_valid"),
        "非计划产物不应跑 flow 校验"
    );
    assert!(!report.ok, "没有字段级判据的旧格式不能报通过");
    assert!(!entry(&report, "legacy:unverified").ok);
}
