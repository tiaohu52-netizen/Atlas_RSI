use super::*;
use serde_json::{json, Value};

fn base_plan() -> Value {
    json!({
        "schema": "atlas.plan/1",
        "meta": {
            "title": "flow test",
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
                "id": "measure_a",
                "op": "measure_metric",
                "params": {"expr": {"atom": "act", "module": "m0"}},
                "inputs": [{"node": "load", "port": "dataset"}],
                "outputs": [{"port": "metric", "type": "MetricSeries"}],
                "cost": {"forward": 20},
                "status": "ready"
            },
            {
                "id": "measure_b",
                "op": "measure_metric",
                "params": {"expr": {"op": "rms", "arg": {"atom": "param", "module": "m1", "slice": {"dim": [0, 8]}}}},
                "inputs": [{"node": "load", "port": "dataset"}],
                "outputs": [{"port": "metric", "type": "MetricSeries"}],
                "cost": {"forward": 20},
                "status": "ready"
            },
            {
                "id": "compare",
                "op": "compare",
                "params": {"method": "paired_t", "bootstrap": 1000, "alpha": 0.05},
                "inputs": [
                    {"node": "measure_a", "port": "metric"},
                    {"node": "measure_b", "port": "metric"}
                ],
                "outputs": [{"port": "delta", "type": "Delta"}],
                "cost": {"forward": 5},
                "status": "ready"
            },
            {
                "id": "decide",
                "op": "decide",
                "params": {"rule": "p_lt_alpha_and_abs_delta_ge", "min_abs_delta": 0.1},
                "inputs": [{"node": "compare", "port": "delta"}],
                "outputs": [{"port": "decision", "type": "Decision"}],
                "cost": {"forward": 5},
                "status": "ready"
            }
        ]
    })
}

fn run(value: &Value) -> Receipt {
    validate_json(serde_json::to_vec(value).unwrap().as_slice())
}

fn codes(receipt: &Receipt) -> Vec<&str> {
    receipt.checks.iter().map(|c| c.code.as_str()).collect()
}

fn assert_rejected(value: &Value, code: &str) -> Receipt {
    let receipt = run(value);
    assert_eq!(
        receipt.status,
        ReceiptStatus::Rejected,
        "checks: {:?}",
        receipt.checks
    );
    assert!(
        codes(&receipt).contains(&code),
        "expected code {code}, got {:?}",
        receipt.checks
    );
    receipt
}

#[test]
fn valid_plan_is_accepted() {
    let receipt = run(&base_plan());
    assert_eq!(
        receipt.status,
        ReceiptStatus::Valid,
        "checks: {:?}",
        receipt.checks
    );
    assert!(receipt.checks.is_empty());
    assert_eq!(receipt.plan_sha256.len(), 64);
    assert!(receipt.next_action.is_none());
    assert_eq!(receipt.budget.limit_forward, 100);
    assert_eq!(receipt.budget.used_forward, 60);
    assert_eq!(receipt.nodes.len(), 5);
    assert!(receipt.nodes.iter().all(|n| n.status == NodeStatus::Ready));
}

#[test]
fn valid_plan_with_path_has_next_action() {
    let bytes = serde_json::to_vec(&base_plan()).unwrap();
    let receipt = validate_json_with_path(&bytes, Some("work/plan.json"));
    assert_eq!(receipt.status, ReceiptStatus::Valid);
    let action = receipt.next_action.expect("next_action");
    assert_eq!(action.command, RUN_FLOW_COMMAND);
    assert_eq!(action.arguments.plan, "work/plan.json");
}

#[test]
fn unknown_field_is_rejected() {
    let mut plan = base_plan();
    plan["surprise"] = json!(1);
    assert_rejected(&plan, "plan/unknown_field");
}

#[test]
fn unknown_param_field_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][0]["params"]["surprise"] = json!(1);
    assert_rejected(&plan, "plan/unknown_field");
}

#[test]
fn duplicate_node_id_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][1]["id"] = json!("load");
    assert_rejected(&plan, "node/duplicate_id");
}

#[test]
fn cycle_is_rejected_and_reports_nodes() {
    let plan = json!({
        "schema": "atlas.plan/1",
        "meta": {
            "title": "cycle",
            "model": {"id": "m", "weight_hash": "abcdef0123456789"},
            "corpus": {"id": "c", "fingerprint": "abcdef0123456789"},
            "seed": 1,
            "budget": {"max_forward": 100}
        },
        "nodes": [
            {
                "id": "va",
                "op": "measure_metric",
                "params": {"expr": {"atom": "act", "module": "m0"}},
                "inputs": [{"node": "vb", "port": "metric"}],
                "outputs": [{"port": "metric", "type": "MetricSeries"}],
                "cost": {"forward": 1},
                "status": "ready"
            },
            {
                "id": "vb",
                "op": "measure_metric",
                "params": {"expr": {"atom": "act", "module": "m0"}},
                "inputs": [{"node": "va", "port": "metric"}],
                "outputs": [{"port": "metric", "type": "MetricSeries"}],
                "cost": {"forward": 1},
                "status": "ready"
            }
        ]
    });
    let receipt = assert_rejected(&plan, "graph/cycle");
    let cycle = receipt
        .checks
        .iter()
        .find(|c| c.code == "graph/cycle")
        .unwrap();
    assert!(cycle.subject.contains("va"));
    assert!(cycle.subject.contains("vb"));
    assert!(cycle.message.contains("va"));
    assert!(cycle.message.contains("vb"));
}

#[test]
fn port_type_mismatch_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][4]["inputs"][0] = json!({"node": "measure_a", "port": "metric"});
    let receipt = assert_rejected(&plan, "input/type_mismatch");
    assert!(!codes(&receipt).contains(&"output/type_mismatch"));
}

#[test]
fn output_type_mismatch_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][0]["outputs"][0]["type"] = json!("MetricSeries");
    assert_rejected(&plan, "output/type_mismatch");
}

#[test]
fn unknown_input_node_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][1]["inputs"][0]["node"] = json!("ghost");
    assert_rejected(&plan, "input/unknown_node");
}

#[test]
fn unknown_output_port_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][1]["inputs"][0]["port"] = json!("nope");
    assert_rejected(&plan, "input/unknown_port");
}

#[test]
fn budget_exceeded_is_rejected() {
    let mut plan = base_plan();
    plan["meta"]["budget"]["max_forward"] = json!(5);
    let receipt = assert_rejected(&plan, "budget/exceeded");
    assert_eq!(receipt.budget.used_forward, 60);
    assert_eq!(receipt.budget.limit_forward, 5);
}

#[test]
fn invalid_intervene_slice_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"].as_array_mut().unwrap().push(json!({
        "id": "iv",
        "op": "intervene",
        "params": {
            "module": "m0",
            "where": "output",
            "slice": [4, 4],
            "primitive": "ablate"
        },
        "inputs": [{"node": "load", "port": "dataset"}],
        "outputs": [{"port": "dataset", "type": "Dataset"}],
        "cost": {"forward": 0},
        "status": "ready"
    }));
    assert_rejected(&plan, "slice/invalid");
}

#[test]
fn scale_missing_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"].as_array_mut().unwrap().push(json!({
        "id": "iv",
        "op": "intervene",
        "params": {
            "module": "m0",
            "where": "input",
            "slice": [0, 4],
            "primitive": "scale"
        },
        "inputs": [{"node": "load", "port": "dataset"}],
        "outputs": [{"port": "dataset", "type": "Dataset"}],
        "cost": {"forward": 0},
        "status": "ready"
    }));
    assert_rejected(&plan, "params/scale_required");
}

#[test]
fn ready_depending_on_missing_is_blocked_but_plan_valid() {
    let mut plan = base_plan();
    plan["nodes"][0]["status"] = json!("missing");
    plan["nodes"][0]["reason"] = json!("corpus not mounted");
    let receipt = run(&plan);
    assert_eq!(
        receipt.status,
        ReceiptStatus::Valid,
        "checks: {:?}",
        receipt.checks
    );
    let warning = receipt
        .checks
        .iter()
        .find(|c| c.code == "status/blocked_by_dependency")
        .expect("blocked dependency warning");
    assert_eq!(warning.severity, Severity::Warning);
    assert_eq!(warning.subject, "measure_a");
    let load = receipt.nodes.iter().find(|n| n.id == "load").unwrap();
    assert_eq!(load.status, NodeStatus::Missing);
    let measure = receipt.nodes.iter().find(|n| n.id == "measure_a").unwrap();
    assert_eq!(measure.status, NodeStatus::Blocked);
    // 所有节点都被传播为 blocked，执行集为空。
    assert_eq!(receipt.budget.used_forward, 0);
    assert!(receipt.nodes.iter().all(|n| n.status != NodeStatus::Ready));
}

#[test]
fn ready_depending_on_non_ready_counts_only_ready_nodes() {
    let mut plan = base_plan();
    // load 保持 ready；measure_b 声明 missing，因此只有 measure_a 可执行。
    plan["nodes"][2]["status"] = json!("missing");
    plan["nodes"][2]["reason"] = json!("no holdout");
    let receipt = run(&plan);
    assert_eq!(
        receipt.status,
        ReceiptStatus::Valid,
        "checks: {:?}",
        receipt.checks
    );
    assert_eq!(receipt.budget.used_forward, 30); // load 10 + measure_a 20
    assert_eq!(
        receipt
            .nodes
            .iter()
            .find(|n| n.id == "measure_b")
            .unwrap()
            .status,
        NodeStatus::Missing
    );
}

#[test]
fn missing_without_reason_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][0]["status"] = json!("blocked");
    assert_rejected(&plan, "status/reason_required");
}

#[test]
fn unknown_op_is_rejected() {
    let mut plan = base_plan();
    plan["nodes"][0]["op"] = json!("frobnicate");
    let receipt = run(&plan);
    assert_eq!(receipt.status, ReceiptStatus::Rejected);
    assert!(codes(&receipt).contains(&"node/unknown_op"));
    assert!(receipt.next_action.is_none());
}

#[test]
fn invalid_params_ranges_are_rejected() {
    let mut plan = base_plan();
    plan["nodes"][0]["params"]["seq_len"] = json!(8);
    plan["nodes"][3]["params"]["bootstrap"] = json!(10);
    plan["nodes"][3]["params"]["alpha"] = json!(1.5);
    let receipt = assert_rejected(&plan, "params/range");
    let subjects: Vec<&str> = receipt
        .checks
        .iter()
        .filter(|c| c.code == "params/range")
        .map(|c| c.subject.as_str())
        .collect();
    assert!(subjects.contains(&"load.seq_len"));
    assert!(subjects.contains(&"compare.bootstrap"));
    assert!(subjects.contains(&"compare.alpha"));
}
