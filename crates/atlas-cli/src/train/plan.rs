//! 计划与谱系：训练计划、显式执行请求与谱系校验。

use std::path::Path;

use serde_json::{json, Value};

use super::*;
use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

pub(super) fn plan_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "训练计划请求")?;
    let request: Value = read_json(Path::new(request_path))?;
    let result = plan_request(&request)?;
    if let Some(output) = args.flag("out") {
        write_json(Path::new(output), &result)?;
    }
    emit_json(&result, args.switch("json"))
}

pub(super) fn plan_request(request: &Value) -> Result<Value, Fault> {
    let base_model = request.get("base_model").cloned()
        .ok_or_else(|| Fault::Usage("训练计划请求缺 base_model".to_string()))?;
    let mut execution = request.get("execution").cloned()
        .ok_or_else(|| Fault::Usage("训练计划请求缺 execution；训练参数必须由调用方显式给出".to_string()))?;
    if execution.get("schema").and_then(Value::as_str) != Some(atlas_train::SCHEMA_TRAINING_RUN_REQUEST) {
        return Err(Fault::Usage("execution.schema 必须是 atlas.training_run_request/1".to_string()));
    }
    let chapters = request.get("chapters").and_then(Value::as_array)
        .ok_or_else(|| Fault::Usage("训练计划请求缺 chapters 测量".to_string()))?;
    if chapters.is_empty() {
        return Err(Fault::Usage("chapters 不能为空".to_string()));
    }
    let effects = atlas_train::execute("chapter_effects", json!({
        "chapters": chapters,
        "estimator": request.pointer("/protocol/effect_estimator").and_then(Value::as_str).unwrap_or("paired_cohens_dz"),
        "unit": request.pointer("/protocol/unit").and_then(Value::as_str).unwrap_or("scalar"),
    })).map_err(|error| Fault::Runtime(format!("章级效应测量失败：{error}")))?;
    let authority = json!({"status": "proposed", "requires": "user", "proposer": "atlas.train"});
    let baseline = request.get("baseline").cloned();
    let experience_refs = request.get("experience_refs").cloned();
    execution["authority"] = authority.clone();
    if effects.get("status").and_then(Value::as_str) != Some("ready") {
        return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": effects.get("status").cloned().unwrap_or_else(|| json!("undetermined")),
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {},
            "reason": effects.get("reason").cloned(),
        }));
    }
    let sd_chapter = effects.get("sd_delta").and_then(Value::as_f64)
        .ok_or_else(|| Fault::Runtime("章级效应缺少 sd_delta".to_string()))?;
    let mut missing_fields = Vec::new();
    for key in ["mde", "alpha", "power"] {
        if request.pointer(&format!("/protocol/{key}")).and_then(Value::as_f64).is_none() {
            missing_fields.push(format!("protocol.{key}"));
        }
    }
    for key in ["id", "model", "adapter", "windows", "train_ctx", "lr", "kl_beta", "max_grad_norm", "dry_run", "output", "lineage"] {
        if execution.get(key).is_none() {
            missing_fields.push(format!("execution.{key}"));
        }
    }
    if !missing_fields.is_empty() {
        return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": "missing",
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt")},
            "reason": format!("caller-supplied fields are required: {}", missing_fields.join(", ")),
            "baseline": baseline,
            "experience_refs": experience_refs,
        }));
    }

    if let Err(error) = validate_run_lineage(&execution) {
        return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": "missing",
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt")},
            "reason": error.to_string(),
        }));
    }

    let mde = match request.pointer("/protocol/mde").and_then(Value::as_f64) {
        Some(value) => value,
        None => return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": "missing",
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt")},
            "reason": "protocol.mde must be supplied explicitly by the caller",
        })),
    };
    let alpha = match request.pointer("/protocol/alpha").and_then(Value::as_f64) {
        Some(value) => value,
        None => return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": "missing",
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt")},
            "reason": "protocol.alpha must be supplied explicitly by the caller",
        })),
    };
    let power = match request.pointer("/protocol/power").and_then(Value::as_f64) {
        Some(value) => value,
        None => return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": "missing",
            "base_model": base_model,
            "measured": {"chapter_effects": effects},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt")},
            "reason": "protocol.power must be supplied explicitly by the caller",
        })),
    };
    let sample = atlas_train::execute("paired_sample_size", json!({
        "sd_chapter": {"value": sd_chapter, "source": {"source": "atlas:chapter-effects"}},
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "estimator": "normal_approximation_paired",
        "alternative": "two_sided",
    })).map_err(|error| Fault::Runtime(format!("样本量测量失败：{error}")))?;
    if sample.get("status").and_then(Value::as_str) != Some("ready") {
        return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": sample.get("status").cloned().unwrap_or_else(|| json!("undetermined")),
            "base_model": base_model,
            "measured": {"chapter_effects": effects, "sample_size": sample},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {},
            "reason": sample.get("reason").cloned(),
        }));
    }
    let required = sample.get("n_pairs").and_then(Value::as_u64)
        .ok_or_else(|| Fault::Runtime("样本量结果缺少 n_pairs".to_string()))? as usize;
    let directions = request.get("directions").and_then(Value::as_array).cloned()
        .ok_or_else(|| Fault::Usage("训练计划请求缺 directions 排序".to_string()))?;
    let rank_request = atlas_train::RankDirectionsRequest {
        items: directions.iter().map(|direction| atlas_train::DirectionRankInput {
            id: direction.get("chapter").map(|value| value.to_string()).unwrap_or_default(),
            value: match direction.get("alignment").and_then(Value::as_f64) {
                Some(value) => atlas_train::MeasuredInput::supplied(value),
                None => atlas_train::MeasuredInput::missing(),
            },
        }).collect(),
        select: Some(required as u64),
        split_half: None,
    };
    let ranked = atlas_train::rank_directions(&rank_request);
    if ranked.status != atlas_train::TrainState::Ready {
        return Ok(json!({
            "schema": atlas_train::SCHEMA_TRAIN_PLAN,
            "status": ranked.status.as_str(),
            "base_model": base_model,
            "measured": {"chapter_effects": effects, "sample_size": sample},
            "selected_chapters": [],
            "execution_request": execution,
            "authority": authority,
            "receipts": {"chapter_effects": effects.get("receipt"), "sample_size": sample.get("receipt")},
            "reason": ranked.reason,
        }));
    }
    let by_id = directions.iter().filter_map(|direction| {
        direction.get("chapter").map(|chapter| (chapter.to_string(), direction.clone()))
    }).collect::<std::collections::HashMap<_, _>>();
    let selected: Vec<Value> = ranked.selected.into_iter()
        .filter_map(|id| by_id.get(&id).cloned())
        .collect();
    execution["selected_chapters"] = json!(selected);
    Ok(json!({
        "schema": atlas_train::SCHEMA_TRAIN_PLAN,
        "status": "ready",
        "base_model": base_model,
        "measured": {"chapter_effects": effects, "sample_size": sample, "mde": mde, "alpha": alpha, "power": power},
        "selected_chapters": selected,
        "execution_request": execution,
        "authority": authority,
        "receipts": {"chapter_effects": effects.get("receipt"), "sample_size": sample.get("receipt")},
        "baseline": baseline,
        "experience_refs": experience_refs,
    }))
}

pub(super) fn validate_run_lineage(request: &Value) -> Result<(), Fault> {
    let model = request.get("model").and_then(Value::as_str)
        .ok_or_else(|| Fault::Usage("训练请求缺 model".to_string()))?;
    let lineage = request.get("lineage").and_then(Value::as_object)
        .ok_or_else(|| Fault::Usage("训练请求缺 lineage".to_string()))?;
    for key in ["base_model", "root_model"] {
        if lineage.get(key).and_then(Value::as_str) != Some(model) {
            return Err(Fault::Usage(format!("lineage.{} 必须与 model 相同", key)));
        }
    }
    match lineage.get("initialization").and_then(Value::as_str) {
        Some("fresh") => {
            if lineage.get("parent_adapter").map_or(false, |value| !value.is_null()) {
                return Err(Fault::Usage("fresh lineage 的 parent_adapter 必须为 null".to_string()));
            }
        }
        Some("continued") => {
            if lineage.get("parent_adapter").and_then(Value::as_str).map_or(true, |value| value.is_empty()) {
                return Err(Fault::Usage("continued lineage 必须给出 parent_adapter".to_string()));
            }
            if lineage.get("parent_run_id").and_then(Value::as_str).map_or(true, |value| value.is_empty()) {
                return Err(Fault::Usage("continued lineage 必须给出 parent_run_id".to_string()));
            }
            if lineage.get("parent_adapter_sha256").and_then(Value::as_str).map_or(true, |value| value.is_empty()) {
                return Err(Fault::Usage("continued lineage 必须给出 parent_adapter_sha256".to_string()));
            }
        }
        _ => return Err(Fault::Usage("lineage.initialization 必须是 fresh 或 continued".to_string())),
    }
    Ok(())
}
