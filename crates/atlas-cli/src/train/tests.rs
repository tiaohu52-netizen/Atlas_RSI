use super::*;
use super::audit::evaluate_request;
use super::plan::{plan_request, validate_run_lineage};
use super::promotion::{promote_request, status_request};
use serde_json::json;

fn request() -> Value {
    json!({
        "head_store": "unused",
        "run_id": "run-1",
        "candidate": {
            "lineage": {"base_model": "base", "root_model": "base"},
            "adapter": "candidate.gguf"
        },
        "evaluation": {
            "status": "ready",
            "gates": [{"id": "nll", "status": "passed"}]
        }
    })
}

fn temp_store(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("atlas-train-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn promote_rejects_failed_gate() {
    let store = temp_store("failed-gate");
    let mut value = request();
    value["head_store"] = json!(store);
    value["evaluation"]["gates"][0]["status"] = json!("failed");
    assert!(promote_request(&value).is_err());
    assert!(!store.join("head.json").exists());
    let _ = fs::remove_dir_all(store);
}

#[test]
fn promote_rejects_non_base_derived_candidate() {
    let store = temp_store("non-base");
    let mut value = request();
    value["head_store"] = json!(store);
    value["candidate"]["lineage"]["root_model"] = json!("adapter-parent");
    assert!(promote_request(&value).is_err());
    assert!(!store.join("head.json").exists());
    let _ = fs::remove_dir_all(store);
}

#[test]
fn promote_writes_head_and_status_reads_it() {
    let store = temp_store("promote");
    let mut value = request();
    value["head_store"] = json!(store);
    let promoted = promote_request(&value).unwrap();
    assert_eq!(promoted["status"], "promoted");
    assert!(store.join("head.json").is_file());
    let status = status_request(&json!({"head_store": store, "run_id": "run-1"})).unwrap();
    assert_eq!(status["head"]["run_id"], "run-1");
    let _ = fs::remove_dir_all(store);
}


#[test]
fn plan_uses_atlas_measurements_and_explicit_execution() {
    let request = json!({
        "base_model": {"path": "base.gguf"},
        "chapters": [
            {"id": "ch1", "baseline": {"value": 2.0}, "arm": {"value": 1.8}},
            {"id": "ch2", "baseline": {"value": 2.1}, "arm": {"value": 1.7}},
            {"id": "ch3", "baseline": {"value": 1.9}, "arm": {"value": 1.6}}
        ],
        "directions": [
            {"chapter": 1, "alignment": 0.4},
            {"chapter": 2, "alignment": 0.9},
            {"chapter": 3, "alignment": 0.7}
        ],
        "protocol": {"mde": 0.5, "alpha": 0.05, "power": 0.8},
        "execution": {
            "schema": "atlas.training_run_request/1",
            "id": "run-test",
            "model": "base.gguf",
            "adapter": "fresh.gguf",
            "windows": "windows.json",
            "train_ctx": 8192,
            "lr": 1e-3,
            "kl_beta": 0.0,
            "max_grad_norm": 1.0,
            "dry_run": true,
            "output": "candidate.bin",
            "lineage": {"base_model": "base.gguf", "root_model": "base.gguf", "initialization": "fresh", "parent_adapter": null},
            "authority": {"status": "approved"}
        }
    });
    let plan = plan_request(&request).unwrap();
    assert_eq!(plan["status"], "ready");
    assert_eq!(plan["authority"]["status"], "proposed");
    assert_eq!(plan["execution_request"]["model"], "base.gguf");
    assert_eq!(plan["execution_request"]["authority"]["status"], "proposed");
    assert_eq!(plan["execution_request"]["selected_chapters"], plan["selected_chapters"]);
    assert!(!plan["selected_chapters"].as_array().unwrap().is_empty());
}

#[test]
fn plan_reports_missing_when_directions_are_insufficient() {
    let request = json!({
        "base_model": {"path": "base.gguf"},
        "chapters": [
            {"id": "ch1", "baseline": {"value": 2.0}, "arm": {"value": 1.8}},
            {"id": "ch2", "baseline": {"value": 2.1}, "arm": {"value": 1.7}},
            {"id": "ch3", "baseline": {"value": 1.9}, "arm": {"value": 1.6}}
        ],
        "directions": [{"chapter": 1, "alignment": 0.4}],
        "protocol": {"mde": 0.01, "alpha": 0.05, "power": 0.8},
        "execution": {
            "schema": "atlas.training_run_request/1",
            "id": "run-test",
            "model": "base.gguf",
            "adapter": "fresh.gguf",
            "windows": "windows.json",
            "train_ctx": 8192,
            "lr": 1e-3,
            "kl_beta": 0.0,
            "max_grad_norm": 1.0,
            "dry_run": true,
            "output": "candidate.bin",
            "lineage": {"base_model": "base.gguf", "root_model": "base.gguf", "initialization": "fresh", "parent_adapter": null},
            "authority": {"status": "approved"}
        }
    });
    let plan = plan_request(&request).unwrap();
    assert_eq!(plan["status"], "missing");
    assert!(plan["selected_chapters"].as_array().unwrap().is_empty());
}


#[test]
fn evaluation_uses_explicit_aggregate_gates() {
    let request = json!({
        "run_id": "run-eval",
        "baseline": {"nll": {"value": 2.0}, "gradient": {"value": [1.0, 0.0]}},
        "candidate": {
            "nll": {"value": 1.9},
            "gradient": {"value": [1.0, 0.1]},
            "positions": {"value": 8192},
            "seconds": {"value": 8.0},
            "windows": {"value": 1}
        },
        "chapters": [
            {"id": "ch1", "baseline": {"value": 2.0}, "arm": {"value": 1.8}},
            {"id": "ch2", "baseline": {"value": 2.1}, "arm": {"value": 1.7}},
            {"id": "ch3", "baseline": {"value": 1.9}, "arm": {"value": 1.6}}
        ],
        "inference": {"confidence_level": 0.95, "bootstrap_resamples": 100, "permutations": 100, "seed": 7},
        "gates": [
            {"id": "nll_delta", "max": 0.2, "unit": "nll"},
            {"id": "gradient_cosine", "min": 0.9, "unit": "cosine"}
        ]
    });
    let evaluation = evaluate_request(&request).unwrap();
    assert_eq!(evaluation["status"], "ready");
    assert_eq!(evaluation["gates"][0]["status"], "passed");
    assert_eq!(evaluation["gates"][1]["status"], "passed");
}

#[test]
fn evaluation_records_failed_gate_without_changing_head() {
    let request = json!({
        "run_id": "run-eval-fail",
        "baseline": {"nll": {"value": 2.0}, "gradient": {"value": [1.0, 0.0]}},
        "candidate": {
            "nll": {"value": 2.2},
            "gradient": {"value": [1.0, 0.1]},
            "positions": {"value": 8192},
            "seconds": {"value": 8.0},
            "windows": {"value": 1}
        },
        "chapters": [
            {"id": "ch1", "baseline": {"value": 2.0}, "arm": {"value": 2.2}},
            {"id": "ch2", "baseline": {"value": 2.1}, "arm": {"value": 2.3}},
            {"id": "ch3", "baseline": {"value": 1.9}, "arm": {"value": 2.1}}
        ],
        "inference": {"confidence_level": 0.95, "bootstrap_resamples": 100, "permutations": 100, "seed": 7},
        "gates": [{"id": "nll_delta", "max": 0.1, "unit": "nll"}]
    });
    let evaluation = evaluate_request(&request).unwrap();
    assert_eq!(evaluation["gates"][0]["status"], "failed");
}


#[test]
fn run_request_rejects_non_fresh_lineage() {
    let mut value = json!({
        "schema": "atlas.training_run_request/1",
        "model": "base.gguf",
        "lineage": {"base_model": "base.gguf", "root_model": "old-adapter", "initialization": "fresh", "parent_adapter": null}
    });
    assert!(validate_run_lineage(&value).is_err());
    value["lineage"]["root_model"] = json!("base.gguf");
    value["lineage"]["initialization"] = json!("resumed");
    assert!(validate_run_lineage(&value).is_err());
}


#[test]
fn plan_reports_missing_protocol_without_choosing_it() {
    let request = json!({
        "base_model": {"path": "base.gguf"},
        "chapters": [
            {"id": "ch1", "baseline": {"value": 2.0}, "arm": {"value": 1.8}},
            {"id": "ch2", "baseline": {"value": 2.1}, "arm": {"value": 1.7}},
            {"id": "ch3", "baseline": {"value": 1.9}, "arm": {"value": 1.6}}
        ],
        "directions": [{"chapter": 1, "alignment": 0.4}],
        "execution": {
            "schema": "atlas.training_run_request/1",
            "model": "base.gguf",
            "lineage": {"base_model": "base.gguf", "root_model": "base.gguf", "initialization": "fresh", "parent_adapter": null}
        }
    });
    let plan = plan_request(&request).unwrap();
    assert_eq!(plan["status"], "missing");
    assert!(plan["reason"].as_str().unwrap().contains("protocol.mde"));
    assert_eq!(plan["authority"]["status"], "proposed");
}
