//! 实验登记：训练实验的登记、基线与拒绝。

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::*;
use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

pub(super) fn init_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "实验初始化请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    if request.get("schema").and_then(Value::as_str) != Some(atlas_train::SCHEMA_TRAINING_EXPERIMENT_REQUEST) {
        return Err(Fault::Usage("init 只接受 atlas.training_experiment_request/1".to_string()));
    }
    let id = request.get("id").and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| Fault::Usage("实验请求缺 id".to_string()))?;
    let model = request.get("base_model").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("实验请求缺 base_model".to_string()))?;
    let windows = request.get("windows").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("实验请求缺 windows".to_string()))?;
    let validation = request.get("validation").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("实验请求缺 validation".to_string()))?;
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("实验请求缺 head_store".to_string()))?;
    let init = request.get("adapter_init").filter(|value| !value.is_null())
        .map(|value| value.as_object().ok_or_else(|| Fault::Usage("adapter_init 必须是对象或 null".to_string())))
        .transpose()?;
    if let Some(init) = init {
        for key in ["out", "start", "count", "rank", "alpha", "seed"] {
            if init.get(key).is_none() {
                return Err(Fault::Usage(format!("adapter_init 缺 {key}")));
            }
        }
    }
    let model_path = Path::new(model);
    let windows_path = Path::new(windows);
    let validation_path = Path::new(validation);
    if !model_path.is_file() || !windows_path.is_file() || !validation_path.is_file() {
        return Err(Fault::Usage("base_model、windows 和 validation 必须指向已有文件".to_string()));
    }
    let store_path = PathBuf::from(store);
    let experiment_dir = store_path.join("experiments").join(id);
    let manifest_path = experiment_dir.join("experiment.json");
    if manifest_path.exists() {
        return Err(Fault::Runtime(format!("实验已存在：{}", manifest_path.display())));
    }
    fs::create_dir_all(&experiment_dir).map_err(|error| Fault::Runtime(error.to_string()))?;
    let model_sha256 = sha256_file(model_path)?;
    let (adapter_value, experiment_status) = if let Some(init) = init {
        let adapter_out = init.get("out").and_then(Value::as_str)
            .ok_or_else(|| Fault::Usage("adapter_init.out 必须是路径".to_string()))?;
        let adapter_path = PathBuf::from(adapter_out);
        if let Some(parent) = adapter_path.parent() { fs::create_dir_all(parent).map_err(|error| Fault::Runtime(error.to_string()))?; }
        if !adapter_path.exists() {
            let root = crate::worker::runtime_root()?.path;
            let script = root.join("external").join("executors").join("prism_lora_init.py");
            if !script.is_file() { return Err(Fault::Runtime(format!("缺少 fresh LoRA 执行器 {}", script.display()))); }
            let status = Command::new(crate::worker::python_command(None))
                .arg("-I").arg(&script)
                .arg("--model").arg(model_path)
                .arg("--start").arg(init.get("start").and_then(Value::as_u64).ok_or_else(|| Fault::Usage("adapter_init.start 必须是整数".to_string()))?.to_string())
                .arg("--count").arg(init.get("count").and_then(Value::as_u64).ok_or_else(|| Fault::Usage("adapter_init.count 必须是整数".to_string()))?.to_string())
                .arg("--rank").arg(init.get("rank").and_then(Value::as_u64).ok_or_else(|| Fault::Usage("adapter_init.rank 必须是整数".to_string()))?.to_string())
                .arg("--alpha").arg(init.get("alpha").and_then(Value::as_f64).ok_or_else(|| Fault::Usage("adapter_init.alpha 必须是数值".to_string()))?.to_string())
                .arg("--seed").arg(init.get("seed").and_then(Value::as_u64).ok_or_else(|| Fault::Usage("adapter_init.seed 必须是整数".to_string()))?.to_string())
                .arg("--out").arg(&adapter_path)
                .current_dir(&root).status()
                .map_err(|error| Fault::Runtime(format!("无法启动 fresh LoRA 执行器：{error}")))?;
            if !status.success() { return Err(Fault::Runtime("fresh LoRA 初始化失败".to_string())); }
        }
        let meta_path = PathBuf::from(adapter_out.to_string() + ".meta.json");
        let meta: Value = read_json(&meta_path)?;
        if meta.get("schema").and_then(Value::as_str) != Some("atlas.bonsai.lora_seed/1") {
            return Err(Fault::Runtime("fresh LoRA sidecar schema 不支持".to_string()));
        }
        let adapter_sha256 = sha256_file(&adapter_path)?;
        if meta.get("base_model_sha256").and_then(Value::as_str) != Some(model_sha256.as_str()) {
            return Err(Fault::Runtime("fresh LoRA sidecar 基座摘要不匹配".to_string()));
        }
        if meta.get("adapter_sha256").and_then(Value::as_str) != Some(adapter_sha256.as_str()) {
            return Err(Fault::Runtime("fresh LoRA sidecar adapter 摘要不匹配".to_string()));
        }
        let canonical_model = model_path.canonicalize().map_err(|error| Fault::Runtime(error.to_string()))?;
        let canonical_adapter = adapter_path.canonicalize().map_err(|error| Fault::Runtime(error.to_string()))?;
        if PathBuf::from(meta.get("base_model").and_then(Value::as_str).unwrap_or_default()).canonicalize().ok() != Some(canonical_model) {
            return Err(Fault::Runtime("fresh LoRA sidecar 基座路径不匹配".to_string()));
        }
        if PathBuf::from(meta.get("adapter").and_then(Value::as_str).unwrap_or_default()).canonicalize().ok() != Some(canonical_adapter) {
            return Err(Fault::Runtime("fresh LoRA sidecar adapter 路径不匹配".to_string()));
        }
        (json!({"path": adapter_path, "sha256": adapter_sha256, "meta": meta_path, "init": init}), "initialized")
    } else {
        (Value::Null, "awaiting_adapter_spec")
    };
    let experiment = json!({
        "schema": atlas_train::SCHEMA_TRAINING_EXPERIMENT,
        "id": id,
        "base_model": {"path": model_path, "sha256": model_sha256},
        "adapter": adapter_value,
        "windows": windows_path,
        "validation": validation_path,
        "head_store": store_path,
        "lineage": {"base_model": model_path, "root_model": model_path, "initialization": "fresh", "parent_adapter": null},
        "status": experiment_status,
        "created_at_unix_s": unix_time()?,
    });
    write_json(&manifest_path, &experiment)?;
    if let Some(output) = args.flag("out") { write_json(Path::new(output), &experiment)?; }
    emit_json(&experiment, args.switch("json"))
}

pub(super) fn baseline_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "基线测量请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    if request.get("schema").and_then(Value::as_str) != Some(atlas_train::SCHEMA_TRAINING_BASELINE_REQUEST) {
        return Err(Fault::Usage("baseline 只接受 atlas.training_baseline_request/1".to_string()));
    }
    let experiment_id = request.get("experiment_id").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("基线请求缺 experiment_id".to_string()))?;
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("基线请求缺 head_store".to_string()))?;
    let engine = request.get("engine").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("基线请求缺 engine".to_string()))?;
    let out_dir = request.get("out_dir").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("基线请求缺 out_dir".to_string()))?;
    let manifest_path = experiment_path(Path::new(store), experiment_id);
    let _experiment: Value = read_json(&manifest_path)?;
    let out_path = PathBuf::from(out_dir);
    fs::create_dir_all(&out_path).map_err(|error| Fault::Runtime(error.to_string()))?;
    let root = crate::worker::runtime_root()?.path;
    let script = root.join("external").join("executors").join("prism_eval.py");
    if !script.is_file() { return Err(Fault::Runtime(format!("缺少基线执行器 {}", script.display()))); }
    let telemetry = out_path.join("events.ndjson");
    let status = Command::new(crate::worker::python_command(None))
        .arg("-I").arg(&script)
        .arg("--experiment").arg(&manifest_path)
        .arg("--engine").arg(engine)
        .arg("--out").arg(&out_path)
        .arg("--telemetry").arg(&telemetry)
        .current_dir(&root).status()
        .map_err(|error| Fault::Runtime(format!("无法启动基线执行器：{error}")))?;
    if !status.success() { return Err(Fault::Runtime("基线测量失败".to_string())); }
    let receipt_path = out_path.join("baseline-receipt.json");
    let receipt: Value = read_json(&receipt_path)?;
    let cases = receipt.get("cases").and_then(Value::as_array)
        .ok_or_else(|| Fault::Runtime("基线 receipt 缺 cases".to_string()))?;
    let nll_cases = cases.iter().map(|case| json!({
        "id": case.get("id").and_then(Value::as_str).unwrap_or_default(),
        "nll": {"value": case.get("mean_nll"), "source": {"source": "prism:score_logprobs", "digest": receipt.get("validation_sha256")}},
        "tokens": {"value": case.get("n_target_tokens"), "source": {"source": "prism:score_logprobs", "digest": receipt.get("validation_sha256")}},
    })).collect::<Vec<_>>();
    let nll = atlas_train::execute("nll", json!({"cases": nll_cases}))
        .map_err(|error| Fault::Runtime(format!("基线 NLL 聚合失败：{error}")))?;
    let baseline = json!({
        "schema": atlas_train::SCHEMA_TRAINING_BASELINE,
        "experiment_id": experiment_id,
        "validation_digest": receipt.get("validation_sha256"),
        "model_sha256": receipt.get("model_sha256"),
        "nll": nll,
        "cases": cases,
        "receipt": receipt,
    });
    write_json(&out_path.join("baseline.json"), &baseline)?;
    write_json(&manifest_path.with_file_name("baseline.json"), &baseline)?;
    if let Some(output) = args.flag("out") { write_json(Path::new(output), &baseline)?; }
    emit_json(&baseline, args.switch("json"))
}

pub(super) fn reject_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "候选拒绝请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let store = request.get("head_store").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("拒绝请求缺 head_store".to_string()))?;
    let run_id = request.get("run_id").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("拒绝请求缺 run_id".to_string()))?;
    let evaluation = request.get("evaluation").cloned()
        .ok_or_else(|| Fault::Usage("拒绝请求缺 evaluation".to_string()))?;
    let reason = request.get("reason").and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| Fault::Usage("拒绝请求缺 reason".to_string()))?;
    let evaluation_bytes = serde_json::to_vec(&evaluation).map_err(|error| Fault::Runtime(error.to_string()))?;
    let head_path = Path::new(store).join("head.json");
    let head_digest = if head_path.is_file() {
        let head: Value = read_json(&head_path)?;
        head.get("digest").and_then(Value::as_str).map(str::to_string)
    } else { None };
    let rejection = json!({
        "schema": atlas_train::SCHEMA_TRAINING_REJECTION,
        "run_id": run_id,
        "evaluation_digest": format!("sha256:{}", atlas_digest::sha256_hex(&evaluation_bytes)),
        "reason": reason,
        "head_digest": head_digest,
        "created_at_unix_s": unix_time()?,
    });
    let directory = run_path(Path::new(store), run_id);
    fs::create_dir_all(&directory).map_err(|error| Fault::Runtime(error.to_string()))?;
    write_json(&directory.join("rejection.json"), &rejection)?;
    if let Some(output) = args.flag("out") { write_json(Path::new(output), &rejection)?; }
    emit_json(&rejection, args.switch("json"))
}
