//! 晋升与状态：候选晋升到 head，以及 head 状态的读取。

use std::path::Path;

use serde_json::{json, Value};

use super::*;
use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

pub(super) fn promote_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "头晋升请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let result = promote_request(&request)?;
    if let Some(output) = args.flag("out") {
        write_json(Path::new(output), &result)?;
    }
    emit_json(&result, args.switch("json"))
}

pub(super) fn status_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "状态请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let result = status_request(&request)?;
    if let Some(output) = args.flag("out") {
        write_json(Path::new(output), &result)?;
    }
    emit_json(&result, args.switch("json"))
}

pub(super) fn promote_request(request: &Value) -> Result<Value, Fault> {
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("头晋升请求缺 head_store".to_string()))?;
    let run_id = request.get("run_id").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("头晋升请求缺 run_id".to_string()))?;
    let candidate = request.get("candidate").cloned()
        .ok_or_else(|| Fault::Usage("头晋升请求缺 candidate".to_string()))?;
    let evaluation = request.get("evaluation").cloned()
        .ok_or_else(|| Fault::Usage("头晋升请求缺 evaluation".to_string()))?;
    if evaluation.get("status").and_then(Value::as_str) != Some("ready") {
        return Err(Fault::Runtime("候选评估不是 ready，不能晋升".to_string()));
    }
    let gates = evaluation.get("gates").and_then(Value::as_array)
        .ok_or_else(|| Fault::Usage("evaluation.gates 必须是非空数组".to_string()))?;
    if gates.is_empty() {
        return Err(Fault::Usage("evaluation.gates 不能为空".to_string()));
    }
    for gate in gates {
        if gate.get("status").and_then(Value::as_str) != Some("passed") {
            return Err(Fault::Runtime(format!("聚合门禁未通过：{}", gate.get("id").and_then(Value::as_str).unwrap_or("unknown"))));
        }
    }
    let base_model = candidate.pointer("/lineage/base_model").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("candidate.lineage.base_model 缺失".to_string()))?;
    let root_model = candidate.pointer("/lineage/root_model").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("candidate.lineage.root_model 缺失".to_string()))?;
    if base_model != root_model {
        return Err(Fault::Runtime("候选不是 base-derived；拒绝晋升".to_string()));
    }
    let store_path = PathBuf::from(store);
    fs::create_dir_all(&store_path).map_err(|error| Fault::Runtime(format!("建头存储目录失败：{error}")))?;
    let head_path = store_path.join("head.json");
    let previous = if head_path.is_file() { Some(read_json::<Value, _>(&head_path)?) } else { None };
    if let Some(expected) = request.get("expected_head_digest").and_then(Value::as_str) {
        let actual = previous.as_ref().and_then(|head| head.get("digest")).and_then(Value::as_str).unwrap_or("");
        if actual != expected {
            return Err(Fault::Runtime(format!("头已变化：expected {expected}, actual {actual}")));
        }
    }
    let evaluation_bytes = serde_json::to_vec(&evaluation).map_err(|error| Fault::Runtime(error.to_string()))?;
    let candidate_bytes = serde_json::to_vec(&candidate).map_err(|error| Fault::Runtime(error.to_string()))?;
    let digest = format!("sha256:{}", atlas_digest::sha256_hex(&evaluation_bytes));
    let head = json!({
        "schema": "atlas.training_head/1",
        "digest": digest,
        "run_id": run_id,
        "candidate": candidate,
        "evaluation_digest": digest,
        "candidate_digest": format!("sha256:{}", atlas_digest::sha256_hex(&candidate_bytes)),
        "promoted_at_unix_s": unix_time()?,
    });
    let temp_path = store_path.join("head.json.tmp");
    write_json(&temp_path, &head)?;
    fs::rename(&temp_path, &head_path).map_err(|error| Fault::Runtime(format!("更新头失败：{error}")))?;
    Ok(json!({
        "schema": "atlas.training_promotion/1",
        "status": "promoted",
        "run_id": run_id,
        "previous": previous,
        "head": head,
    }))
}

pub(super) fn status_request(request: &Value) -> Result<Value, Fault> {
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("状态请求缺 head_store".to_string()))?;
    let head_path = Path::new(store).join("head.json");
    let head = if head_path.is_file() { Some(read_json::<Value, _>(&head_path)?) } else { None };
    let run = request.get("run_id").and_then(Value::as_str).map(|run_id| {
        let path = Path::new(store).join("runs").join(run_id).join("run-receipt.json");
        if path.is_file() { read_json::<Value, _>(&path) } else { Ok(Value::Null) }
    }).transpose()?;
    let experiment = request.get("experiment_id").and_then(Value::as_str).map(|experiment_id| {
        let path = experiment_path(Path::new(store), experiment_id);
        if path.is_file() { read_json::<Value, _>(&path) } else { Ok(Value::Null) }
    }).transpose()?;
    let baseline = request.get("experiment_id").and_then(Value::as_str).map(|experiment_id| {
        let path = experiment_path(Path::new(store), experiment_id).with_file_name("baseline.json");
        if path.is_file() { read_json::<Value, _>(&path) } else { Ok(Value::Null) }
    }).transpose()?;
    Ok(json!({
        "schema": "atlas.training_status/1",
        "head_store": store,
        "head": head,
        "run": run,
        "experiment": experiment,
        "baseline": baseline,
    }))
}
