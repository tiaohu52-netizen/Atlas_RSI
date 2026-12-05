//! 分片结果合并：逐片校验 + 逐输出合并（`merge_shards`）。
//!
//! 与 [`crate::dispatch::merge`] 同一套纪律，只是把「一个外部执行器」换成
//! 「一组按片执行的外部结果」：
//!
//! - 内外都 `ok` 且一致 → 保留内部值（外部是复核）；
//! - 内外都 `ok` 但不一致 → 该输出记 `error`，不静默采信任何一方；
//! - 内部非 `ok`、外部 `ok` → 采用外部值；
//! - 两侧都非 `ok` → 保留更具体原因（`error` > `needs_backend` > `missing`）；
//! - 某片缺结果 / 缺输出 → 该输出记 `error` 并指名，**不因其它片成功而通过**；
//! - 整包状态始终由逐输出状态重新推出。
//!
//! `Err` 只用于协议破口（未知分片、重复结果、schema / 回显计算包不对、
//! 越界输出、内部结果缺输出）；「结果不合格」是数据事实，记 `error` 而不是丢片。

use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::BackendStatus;
use serde_json::{json, Map, Value};

use crate::contract::{
    Computation, ComputationResult, EvaluationProvenance, OutputResult,
};
use crate::dispatch::ComputationDispatch;
use crate::evaluate::Evaluation;
use crate::SCHEMA_COMPUTATION_RESULT;

use super::{shard, ShardOutcome, ShardSpec};

/// 逐片合并外部结果，产出整包 `atlas.computation_result/2`。
///
/// 规则见模块文档。`Err` 只用于「协议破口 / 结构不自洽」（未知分片、重复结果、
/// schema 错、回显的计算包不对、越界输出、内部结果缺输出）；**结果缺输出 /
/// 内外不一致**是数据事实，记成逐输出 `error` 并指名，让整包如实变成 `error`。
pub fn merge_shards(
    dispatch: &ComputationDispatch,
    evaluation: &Evaluation,
    outcomes: &[ShardOutcome],
) -> Result<ComputationResult, String> {
    let plan = shard(dispatch)?;
    let computation = &dispatch.computation;
    let internal = &evaluation.result;
    if internal.outputs.len() != computation.outputs.len() {
        return Err(format!(
            "内部结果有 {} 条输出，计算包声明 {} 条（这是 Atlas 的 bug）",
            internal.outputs.len(),
            computation.outputs.len()
        ));
    }

    let mut by_shard: BTreeMap<&str, &ShardOutcome> = BTreeMap::new();
    for outcome in outcomes {
        let spec = plan
            .shards
            .iter()
            .find(|spec| spec.id == outcome.shard_id)
            .ok_or_else(|| {
                format!(
                    "结果来自未知分片 `{}`；计划里只有：{}",
                    outcome.shard_id,
                    plan.shards
                        .iter()
                        .map(|spec| spec.id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        if by_shard
            .insert(outcome.shard_id.as_str(), outcome)
            .is_some()
        {
            return Err(format!(
                "分片 `{}` 回传了多份结果；一片只能有一份",
                outcome.shard_id
            ));
        }
        validate_outcome(spec, outcome, computation)?;
    }

    let mut outputs = Vec::with_capacity(computation.outputs.len());
    let mut adopted = 0usize;
    let mut disagreements: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();

    for declared in &computation.outputs {
        let ours = internal
            .outputs
            .iter()
            .find(|item| item.id == declared.id)
            .ok_or_else(|| format!("内部结果缺输出 `{}`（这是 Atlas 的 bug）", declared.id))?;
        let mut merged = ours.clone();
        let owner = plan
            .shards
            .iter()
            .find(|spec| spec.outputs.iter().any(|id| id == &declared.id));
        let Some(spec) = owner else {
            // 内部已算出的输出：分片不碰它，原样保留。
            merged
                .meta
                .insert("source".to_string(), Value::String("internal".to_string()));
            outputs.push(merged);
            continue;
        };

        let Some(outcome) = by_shard.get(spec.id.as_str()) else {
            let reason = format!(
                "分片 `{}` 没有回传结果，输出 `{}` 无法确认；整包不因其它片成功就通过",
                spec.id, declared.id
            );
            mark_error(&mut merged, reason);
            merged.meta.insert(
                "source".to_string(),
                Value::String("shard_missing".to_string()),
            );
            merged
                .meta
                .insert("shard".to_string(), Value::String(spec.id.clone()));
            missing.push(declared.id.clone());
            outputs.push(merged);
            continue;
        };

        let Some(other) = outcome
            .result
            .outputs
            .iter()
            .find(|item| item.id == declared.id)
        else {
            let reason = format!(
                "分片 `{}`（后端 `{}`）的结果缺输出 `{}`；算不了也要显式回传 needs_backend，不能省略",
                spec.id, outcome.backend, declared.id
            );
            mark_error(&mut merged, reason);
            merged.meta.insert(
                "source".to_string(),
                Value::String("shard_missing".to_string()),
            );
            merged
                .meta
                .insert("shard".to_string(), Value::String(spec.id.clone()));
            merged.insert_backend(&outcome.backend);
            missing.push(declared.id.clone());
            outputs.push(merged);
            continue;
        };

        match (ours.status.is_ok(), other.status.is_ok()) {
            (true, true) => {
                if crate::dispatch::shape_agree(ours, other) {
                    let receipt_ok = crate::dispatch::external_receipt_verified(
                        &outcome.result,
                        &outcome.backend,
                        &crate::contract::ExecutionReceipt::request_digest(&crate::shard::build_shard(dispatch, &spec.id).expect("validated shard plan")),
                        &crate::contract::ExecutionReceipt::resolved_inputs_digest(&spec.resolved_inputs),
                        Some(&spec.id),
                    );
                    let context_state = crate::dispatch::external_context_state(ours, other);
                    merged.meta.insert(
                        "source".to_string(),
                        Value::String(if receipt_ok && context_state.is_none() { "internal+shard" } else { "internal" }.to_string()),
                    );
                    if !receipt_ok {
                        merged.meta.insert("external_execution".into(), Value::String("unverified".into()));
                    }
                    if let Some(state) = context_state {
                        merged.meta.insert("external_context_status".into(), Value::String(state.into()));
                    }
                    if !other.meta.is_empty() {
                        merged.meta.insert("external_metadata".into(), Value::Object(other.meta.clone()));
                    }
                    merged.meta.insert("shard".to_string(), Value::String(spec.id.clone()));
                    merged.insert_backend(&outcome.backend);
                    merged.meta.insert("shard_evaluator".to_string(), Value::String(outcome.result.provenance.evaluator.clone()));
                } else {
                    let reason = format!(
                        "内外结果不一致：内部 {} vs 分片 `{}`（后端 `{}`）{}；同一测量身份不能有两个解",
                        crate::dispatch::display_shape(ours),
                        spec.id,
                        outcome.backend,
                        crate::dispatch::display_shape(other)
                    );
                    mark_error(&mut merged, reason);
                    merged
                        .meta
                        .insert("source".to_string(), Value::String("conflict".to_string()));
                    merged
                        .meta
                        .insert("shard".to_string(), Value::String(spec.id.clone()));
                    merged.insert_backend(&outcome.backend);
                    disagreements.push(declared.id.clone());
                }
            }
            (false, true) => {
                if !crate::dispatch::external_receipt_verified(
                        &outcome.result,
                        &outcome.backend,
                        &crate::contract::ExecutionReceipt::request_digest(&crate::shard::build_shard(dispatch, &spec.id).expect("validated shard plan")),
                        &crate::contract::ExecutionReceipt::resolved_inputs_digest(&spec.resolved_inputs),
                        Some(&spec.id),
                    ) {
                    crate::dispatch::mark_external_execution(&mut merged.meta, other);
                    merged.status = BackendStatus::Undetermined;
                    merged.value = None;
                    merged.reason = Some("分片外部结果缺少可核验 execution receipt；保留为未验证".into());
                    merged.meta.insert("source".into(), Value::String("external_unverified".into()));
                    merged.meta.insert("shard".into(), Value::String(spec.id.clone()));
                    outputs.push(merged);
                    continue;
                }
                crate::dispatch::mark_external_execution(&mut merged.meta, other);
                merged.status = other.status.clone();
                merged.value = other.value.clone();
                merged.kind = other.kind.clone();
                merged.values = other.values.clone();
                merged.min = other.min;
                merged.max = other.max;
                merged.unit = other.unit.clone();
                merged.level = other.level.clone();
                merged.reference = other.reference.clone();
                merged.uncertainty = other.uncertainty.clone();
                merged.derivation = other.derivation.clone();
                merged.reason = if other.kind == crate::value::ValueKind::Region {
                    other.reason.clone()
                } else {
                    None
                };
                merged.meta.insert(
                    "source".to_string(),
                    Value::String(format!("shard:{}", outcome.backend)),
                );
                merged
                    .meta
                    .insert("shard".to_string(), Value::String(spec.id.clone()));
                merged.insert_backend(&outcome.backend);
                merged.meta.insert(
                    "shard_evaluator".to_string(),
                    Value::String(outcome.result.provenance.evaluator.clone()),
                );
                if let Some(elapsed) = outcome.elapsed_ms.or(outcome.result.provenance.elapsed_ms) {
                    merged
                        .meta
                        .insert("shard_elapsed_ms".to_string(), Value::from(elapsed));
                }
                adopted += 1;
            }
            (false, false) => {
                if crate::dispatch::rank(&other.status) > crate::dispatch::rank(&ours.status) {
                    merged.status = other.status.clone();
                }
                merged.value = None;
                merged.values.clear();
                merged.min = None;
                merged.max = None;
                merged.reason = Some(format!(
                    "内部（{}）：{}；分片 `{}`（后端 `{}`，{}）：{}",
                    ours.status.as_str(),
                    ours.reason.as_deref().unwrap_or("-"),
                    spec.id,
                    outcome.backend,
                    other.status.as_str(),
                    other.reason.as_deref().unwrap_or("-")
                ));
                merged
                    .meta
                    .insert("source".to_string(), Value::String("none".to_string()));
                merged
                    .meta
                    .insert("shard".to_string(), Value::String(spec.id.clone()));
                merged.insert_backend(&outcome.backend);
            }
            (true, false) => {
                // 内部已有真实值、分片回传非 ok：保留内部值，但把分片状态留痕。
                merged
                    .meta
                    .insert("source".to_string(), Value::String("internal".to_string()));
                merged
                    .meta
                    .insert("shard".to_string(), Value::String(spec.id.clone()));
                merged.insert_backend(&outcome.backend);
                merged.meta.insert(
                    "shard_status".to_string(),
                    Value::String(other.status.as_str().to_string()),
                );
            }
        }
        outputs.push(merged);
    }

    // 仍待外部执行的节点：内部与各片都声明过、且最终没有 ok 输出的。
    let resolved_nodes: BTreeSet<&str> = computation
        .outputs
        .iter()
        .filter(|declared| {
            outputs
                .iter()
                .any(|item| item.id == declared.id && item.status.is_ok())
        })
        .map(|declared| declared.node.as_str())
        .collect();
    let mut needs = Vec::new();
    let mut seen = BTreeSet::new();
    for item in internal.provenance.needs_backend.iter().chain(
        outcomes
            .iter()
            .flat_map(|outcome| outcome.result.provenance.needs_backend.iter()),
    ) {
        if resolved_nodes.contains(item.node.as_str()) {
            continue;
        }
        if seen.insert(item.node.clone()) {
            needs.push(item.clone());
        }
    }

    let mut elapsed = internal.provenance.elapsed_ms;
    let mut shard_notes: Vec<Value> = Vec::with_capacity(plan.shards.len());
    let mut provenance_shards: Vec<Value> = Vec::with_capacity(plan.shards.len());
    let mut backends: Vec<String> = Vec::new();
    for spec in &plan.shards {
        let outcome = by_shard.get(spec.id.as_str());
        if let Some(outcome) = outcome {
            elapsed = elapsed.and_then(|total| {
                outcome
                    .elapsed_ms
                    .or(outcome.result.provenance.elapsed_ms)
                    .map(|shard_ms| total.saturating_add(shard_ms))
            });
            if !backends.iter().any(|id| id == &outcome.backend) {
                backends.push(outcome.backend.clone());
            }
        }
        let mut note = json!({
            "id": spec.id,
            "nodes": spec.nodes,
            "outputs": spec.outputs,
            "backend": outcome.map(|item| item.backend.clone()),
            "status": outcome.map(|item| item.result.status.as_str().to_string()),
            "elapsed_ms": outcome.and_then(|item| {
                item.elapsed_ms.or(item.result.provenance.elapsed_ms)
            }),
            "evaluator": outcome.map(|item| item.result.provenance.evaluator.clone()),
        });
        if let Some(outcome) = outcome {
            if let Some(hit) = outcome.result.meta.get("cache_hit") {
                note["cache_hit"] = hit.clone();
            }
        }
        provenance_shards.push(json!({
            "id": spec.id,
            "backend": outcome.map(|item| item.backend.clone()),
            "evaluator": outcome.map(|item| item.result.provenance.evaluator.clone()),
        }));
        shard_notes.push(note);
    }

    let mut meta = Map::new();
    meta.insert("shards".to_string(), Value::Array(shard_notes));
    meta.insert(
        "backends".to_string(),
        Value::Array(backends.iter().cloned().map(Value::String).collect()),
    );
    meta.insert("adopted_outputs".to_string(), Value::from(adopted));
    meta.insert(
        "disagreements".to_string(),
        Value::Array(disagreements.iter().cloned().map(Value::String).collect()),
    );
    meta.insert(
        "missing_outputs".to_string(),
        Value::Array(missing.iter().cloned().map(Value::String).collect()),
    );

    let mut provenance_meta = Map::new();
    provenance_meta.insert("shards".to_string(), Value::Array(provenance_shards));
    let status = ComputationResult::status_of(&outputs);
    let result = ComputationResult {
        schema: SCHEMA_COMPUTATION_RESULT.to_string(),
        computation: computation.id.clone(),
        status,
        outputs,
        provenance: EvaluationProvenance {
            evaluator: format!("{}+shards", internal.provenance.evaluator),
            elapsed_ms: elapsed,
            nodes_total: internal.provenance.nodes_total,
            nodes_evaluated: resolved_nodes.len() as u64,
            needs_backend: needs,
            receipt: None,
            meta: provenance_meta,
        },
        meta,
    };
    let violations = result.violations_against(computation);
    if !violations.is_empty() {
        return Err(format!(
            "合并后的结果不合契约（这是 Atlas 的 bug）：{}",
            violations.join("；")
        ));
    }
    Ok(result)
}

impl OutputResult {
    /// 记录是哪片、哪个后端给出的结果（`meta` 里的审计字段）。
    fn insert_backend(&mut self, backend: &str) {
        self.meta
            .insert("backend".to_string(), Value::String(backend.to_string()));
    }
}

/// 把一个输出改记为 `error`：清掉载荷、写明原因；单位保留（它是声明的）。
fn mark_error(item: &mut OutputResult, reason: String) {
    item.status = BackendStatus::Error;
    item.value = None;
    item.values.clear();
    item.min = None;
    item.max = None;
    item.kind = crate::value::ValueKind::Point;
    // 错误输出仍属 L1/L2/L3：保留派生来源，只清掉值；清掉 derivation 会让
    // 结果自检把“算错”误报成“缺契约”。
    if let Some(derivation) = item.derivation.as_mut() {
        derivation.value = None;
    }
    item.reason = Some(reason);
}

/// 分片回传的整体准入闸：schema、回显的计算包、自洽性、输出不越界。
///
/// 缺输出**不在这里报错**：那是数据事实，由 [`merge_shards`] 记成逐输出
/// `error` 并指名（协议要求「任一片结果缺失时整包仍记 error」）。
fn validate_outcome(
    spec: &ShardSpec,
    outcome: &ShardOutcome,
    computation: &Computation,
) -> Result<(), String> {
    if outcome.backend.trim().is_empty() {
        return Err(format!(
            "分片 `{}` 的结果没有说明 backend；分片执行必须留下「谁算的」",
            spec.id
        ));
    }
    if outcome.result.schema != SCHEMA_COMPUTATION_RESULT {
        return Err(format!(
            "分片 `{}`（后端 `{}`）回传的 schema 是 `{}`，不是 `{SCHEMA_COMPUTATION_RESULT}`",
            spec.id, outcome.backend, outcome.result.schema
        ));
    }
    if outcome.result.computation != computation.id {
        return Err(format!(
            "分片 `{}`（后端 `{}`）回传的计算包 id 是 `{}`，应为 `{}`；分片结果必须回显同一盘算术",
            spec.id, outcome.backend, outcome.result.computation, computation.id
        ));
    }
    let violations = outcome.result.violations();
    if !violations.is_empty() {
        return Err(format!(
            "分片 `{}`（后端 `{}`）的结果不合契约：{}",
            spec.id,
            outcome.backend,
            violations.join("；")
        ));
    }
    for (index, item) in outcome.result.outputs.iter().enumerate() {
        let Some(declared) = computation
            .outputs
            .iter()
            .find(|declared| declared.id == item.id)
        else {
            return Err(format!(
                "分片 `{}`（后端 `{}`）回传了输出 `{}`，但计算包没有声明它；结果不得发明输出",
                spec.id, outcome.backend, item.id
            ));
        };
        if !spec.nodes.iter().any(|node| node == &declared.node) {
            return Err(format!(
                "分片 `{}`（后端 `{}`）回传了输出 `{}`，它落在节点 `{}` 上，不在本片；分片不得越界代算",
                spec.id, outcome.backend, item.id, declared.node
            ));
        }
        let at = format!("outputs[{index}]");
        let identity = computation.output_identity(declared).ok_or_else(|| {
            format!(
                "分片 `{}`（后端 `{}`）的输出 `{}` 引用的节点 / 端口不存在（校验应已拦住）",
                spec.id, outcome.backend, item.id
            )
        })?;
        let violations = crate::validate::identity_violations(&at, &identity, item);
        if !violations.is_empty() {
            return Err(format!(
                "分片 `{}`（后端 `{}`）的输出 `{}` 没有如实回显测量身份：{}",
                spec.id,
                outcome.backend,
                item.id,
                violations.join("；")
            ));
        }
    }
    Ok(())
}
