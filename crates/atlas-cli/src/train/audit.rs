//! 审计与评估：训练审计、测量评估与显式闸门。

use std::path::Path;

use serde_json::{json, Value};

use super::*;
use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

fn audit_check(name: &str, ok: bool, details: Vec<String>) -> atlas_train::TrainingAuditCheck {
    atlas_train::TrainingAuditCheck { name: name.into(), ok, details }
}

pub(super) fn audit_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "训练审计请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("审计请求缺 head_store".to_string()))?;
    let experiment_id = request.get("experiment_id").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("审计请求缺 experiment_id".to_string()))?;
    let store_path = Path::new(store);
    let manifest_path = experiment_path(store_path, experiment_id);
    let experiment: Value = read_json(&manifest_path)?;
    let mut checks = Vec::new();
    let base_model = experiment.pointer("/base_model/path").and_then(Value::as_str).unwrap_or_default();
    let root_model = experiment.pointer("/lineage/root_model").and_then(Value::as_str).unwrap_or_default();
    checks.push(audit_check("experiment_lineage", base_model == root_model
        && experiment.pointer("/lineage/initialization").and_then(Value::as_str) == Some("fresh")
        && experiment.pointer("/lineage/parent_adapter").is_some_and(Value::is_null),
        vec![format!("base_model={base_model}")]));
    let mut run = None;
    let mut evaluation = None;
    if let Some(run_id) = request.get("run_id").and_then(Value::as_str) {
        let receipt_path = run_path(store_path, run_id).join("run-receipt.json");
        let receipt: Value = read_json(&receipt_path)?;
        let model_ok = receipt.get("model_sha256").and_then(Value::as_str)
            == experiment.pointer("/base_model/sha256").and_then(Value::as_str);
        let adapter_ok = receipt.get("adapter_sha256").and_then(Value::as_str)
            == experiment.pointer("/adapter/sha256").and_then(Value::as_str);
        let lineage_ok = receipt.pointer("/plan/lineage/base_model").and_then(Value::as_str) == Some(base_model)
            && receipt.pointer("/plan/lineage/root_model").and_then(Value::as_str) == Some(base_model)
            && matches!(receipt.pointer("/plan/lineage/initialization").and_then(Value::as_str), Some("fresh" | "continued"));
        checks.push(audit_check("run_identity", model_ok && adapter_ok && lineage_ok,
            vec![format!("model_ok={model_ok} adapter_ok={adapter_ok} lineage_ok={lineage_ok}")]));
        let evaluation_path = run_path(store_path, run_id).join("evaluation.json");
        if evaluation_path.is_file() {
            let value: Value = read_json(&evaluation_path)?;
            checks.push(audit_check("evaluation_identity", value.get("run_id").and_then(Value::as_str) == Some(run_id),
                vec![format!("run_id={run_id}")]));
            evaluation = Some(value);
        } else {
            checks.push(audit_check("evaluation_identity", false, vec!["evaluation.json is missing".into()]));
        }
        run = Some(receipt);
    }
    let head_path = store_path.join("head.json");
    let head = if head_path.is_file() { Some(read_json::<Value, _>(&head_path)?) } else { None };
    if let Some(head) = head.as_ref() {
        let candidate_base = head.pointer("/candidate/lineage/base_model").and_then(Value::as_str).unwrap_or_default();
        let candidate_root = head.pointer("/candidate/lineage/root_model").and_then(Value::as_str).unwrap_or_default();
        checks.push(audit_check("head_lineage", candidate_base == base_model && candidate_root == base_model,
            vec![format!("candidate_base={candidate_base}")]));
        if let Some(head_run) = head.get("run_id").and_then(Value::as_str) {
            let evaluation_path = run_path(store_path, head_run).join("evaluation.json");
            if evaluation_path.is_file() {
                let head_evaluation: Value = read_json(&evaluation_path)?;
                let bytes = serde_json::to_vec(&head_evaluation).map_err(|error| Fault::Runtime(error.to_string()))?;
                let digest = format!("sha256:{}", atlas_digest::sha256_hex(&bytes));
                let gates_ok = head_evaluation.get("gates").and_then(Value::as_array)
                    .map_or(false, |gates| !gates.is_empty() && gates.iter().all(|gate| gate.get("status").and_then(Value::as_str) == Some("passed")));
                checks.push(audit_check("head_digest_and_gates", head.get("digest").and_then(Value::as_str) == Some(digest.as_str()) && gates_ok,
                    vec![format!("expected={digest} gates_ok={gates_ok}")]));
            } else {
                checks.push(audit_check("head_digest_and_gates", false, vec!["head evaluation is missing".into()]));
            }
        }
    }
    let status = if checks.iter().all(|check| check.ok) { "ready" } else { "failed" };
    let audit = json!({
        "schema": atlas_train::SCHEMA_TRAINING_AUDIT,
        "status": status,
        "checks": checks,
        "experiment": experiment,
        "run": run,
        "evaluation": evaluation,
        "head": head,
    });
    if let Some(output) = args.flag("out") { write_json(Path::new(output), &audit)?; }
    emit_json(&audit, args.switch("json"))
}

pub(super) fn evaluate_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "训练评估请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let result = if request.get("operation").is_some() {
        atlas_train::execute("evaluate", request)
            .map_err(|error| Fault::Runtime(format!("atlas train evaluate 失败：{error}")))?
    } else {
        evaluate_request(&request)?
    };
    if let Some(output) = args.flag("out") {
        write_json(Path::new(output), &result)?;
    }
    emit_json(&result, args.switch("json"))
}

pub(super) fn evaluate_request(request: &Value) -> Result<Value, Fault> {
    let run_id = request.get("run_id").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("评估请求缺 run_id".to_string()))?;
    let baseline = request.get("baseline").cloned()
        .ok_or_else(|| Fault::Usage("评估请求缺 baseline".to_string()))?;
    let candidate = request.get("candidate").cloned()
        .ok_or_else(|| Fault::Usage("评估请求缺 candidate".to_string()))?;
    let measurements = atlas_train::execute("measurements", json!({
        "baseline_nll": baseline.get("nll").cloned().unwrap_or_else(|| json!({})),
        "arm_nll": candidate.get("nll").cloned().unwrap_or_else(|| json!({})),
        "positions": candidate.get("positions").cloned().unwrap_or_else(|| json!({})),
        "seconds": candidate.get("seconds").cloned().unwrap_or_else(|| json!({})),
        "windows": candidate.get("windows").cloned().unwrap_or_else(|| json!({})),
        "baseline_gradient": baseline.get("gradient").cloned().unwrap_or_else(|| json!({})),
        "arm_gradient": candidate.get("gradient").cloned().unwrap_or_else(|| json!({})),
    })).map_err(|error| Fault::Runtime(format!("训练派生测量失败：{error}")))?;
    let chapters = request.get("chapters").and_then(Value::as_array)
        .ok_or_else(|| Fault::Usage("评估请求缺 chapters".to_string()))?;
    let confidence = request.pointer("/inference/confidence_level").and_then(Value::as_f64)
        .ok_or_else(|| Fault::Usage("inference.confidence_level 必须显式给出".to_string()))?;
    let bootstrap = request.pointer("/inference/bootstrap_resamples").and_then(Value::as_u64)
        .ok_or_else(|| Fault::Usage("inference.bootstrap_resamples 必须显式给出".to_string()))?;
    let permutations = request.pointer("/inference/permutations").and_then(Value::as_u64)
        .ok_or_else(|| Fault::Usage("inference.permutations 必须显式给出".to_string()))?;
    let seed = request.pointer("/inference/seed").and_then(Value::as_u64)
        .ok_or_else(|| Fault::Usage("inference.seed 必须显式给出".to_string()))?;
    let inference = atlas_train::execute("paired_inference", json!({
        "observations": chapters,
        "confidence_level": confidence,
        "bootstrap_resamples": bootstrap,
        "permutations": permutations,
        "seed": seed,
        "estimator": "mean_difference",
    })).map_err(|error| Fault::Runtime(format!("配对推断失败：{error}")))?;
    let specs = request.get("gates").and_then(Value::as_array)
        .ok_or_else(|| Fault::Usage("评估请求缺显式 gates".to_string()))?;
    let mut gates = Vec::new();
    for spec in specs {
        let id = spec.get("id").and_then(Value::as_str)
            .ok_or_else(|| Fault::Usage("gate 缺 id".to_string()))?;
        let unit = spec.get("unit").and_then(Value::as_str).unwrap_or("scalar").to_string();
        let observed = match id {
            "nll_delta" => measurements.pointer("/nll_delta/value").cloned(),
            "nll_relative_delta" => measurements.pointer("/nll_relative_delta/value").cloned(),
            "throughput_positions_per_second" => measurements.pointer("/throughput_positions_per_second/value").cloned(),
            "seconds_per_window" => measurements.pointer("/seconds_per_window/value").cloned(),
            "gradient_cosine" => measurements.pointer("/gradient_cosine/value").cloned(),
            "gradient_norm_ratio" => measurements.pointer("/gradient_norm_ratio/value").cloned(),
            "effect_mean_delta" => inference.get("observed_mean_delta").cloned(),
            "effect_ci_lower" => inference.pointer("/bootstrap_ci/lower").cloned(),
            "effect_ci_upper" => inference.pointer("/bootstrap_ci/upper").cloned(),
            "permutation_p_value" => inference.get("permutation_p_value").cloned(),
            _ => None,
        };
        let mut status = "missing".to_string();
        let mut reason = Some(format!("no measured reading for gate {id}"));
        if let Some(Value::Number(value)) = observed.as_ref() {
            if let Some(value) = value.as_f64() {
                let min = spec.get("min").and_then(Value::as_f64);
                let max = spec.get("max").and_then(Value::as_f64);
                let passed = min.map_or(true, |threshold| value >= threshold)
                    && max.map_or(true, |threshold| value <= threshold);
                status = if passed { "passed" } else { "failed" }.to_string();
                reason = None;
            }
        }
        gates.push(json!({
            "id": id,
            "status": status,
            "observed": observed.unwrap_or(Value::Null),
            "threshold": {"min": spec.get("min"), "max": spec.get("max")},
            "unit": unit,
            "reason": reason,
        }));
    }
    let status = if measurements.get("status").and_then(Value::as_str) != Some("ready")
        || inference.get("status").and_then(Value::as_str) != Some("ready") {
        measurements.get("status").and_then(Value::as_str).unwrap_or("undetermined").to_string()
    } else {
        "ready".to_string()
    };
    Ok(json!({
        "schema": atlas_train::SCHEMA_TRAINING_EVALUATION,
        "status": status,
        "run_id": run_id,
        "baseline": baseline,
        "candidate": candidate,
        "measurements": measurements,
        "inference": inference,
        "gates": gates,
    }))
}
