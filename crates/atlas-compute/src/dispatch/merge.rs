//! External-result merge: one dispatch result, verified receipts, no silent adoption.
//!
//! The parent module owns the packet and receipt shapes; this file only merges
//! already-validated external results with the internal evaluation.

use super::*;
/// 合并内部与外部结果；外部结果不合格时返回 `Err`（不是静默丢弃）。
pub fn merge(
    computation: &Computation,
    internal: &Evaluation,
    external: &ComputationResult,
    backend: &str,
    request: &ComputationDispatch,
    external_elapsed_ms: Option<u64>,
) -> Result<ComputationResult, String> {
    let violations = external.violations_against(computation);
    if !violations.is_empty() {
        return Err(format!(
            "外部执行器 `{backend}` 的结果不合契约：{}",
            violations.join("；")
        ));
    }

    let theirs: BTreeMap<&str, &OutputResult> = external
        .outputs
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect();
    let mut outputs = Vec::with_capacity(internal.result.outputs.len());
    let mut adopted = 0usize;
    let mut disagreements: Vec<String> = Vec::new();

    for declared in &computation.outputs {
        let ours = internal
            .result
            .outputs
            .iter()
            .find(|item| item.id == declared.id)
            .ok_or_else(|| format!("内部结果缺输出 `{}`（这是 Atlas 的 bug）", declared.id))?;
        let others = theirs.get(declared.id.as_str()).copied();
        let mut merged = ours.clone();
        match (ours.status.is_ok(), others.map(|item| item.status.is_ok())) {
            (true, Some(true)) => {
                let other = others.unwrap();
                if !shape_agree(ours, other) {
                    merged.status = BackendStatus::Error;
                    merged.value = None;
                    merged.kind = crate::value::ValueKind::Point;
                    merged.values.clear();
                    merged.min = None;
                    merged.max = None;
                    if let Some(derivation) = merged.derivation.as_mut() {
                        derivation.value = None;
                    }
                    merged.reason = Some(format!(
                        "内外结果不一致：内部 {} vs 外部 {}；同一测量身份不能有两个解",
                        display_shape(ours),
                        display_shape(other)
                    ));
                    merged
                        .meta
                        .insert("source".to_string(), Value::String("conflict".to_string()));
                    disagreements.push(declared.id.clone());
                } else {
                    let receipt_ok = external_receipt_verified(
                        external,
                        backend,
                        &crate::contract::ExecutionReceipt::request_digest(request),
                        &crate::contract::ExecutionReceipt::resolved_inputs_digest(&request.resolved),
                        None,
                    );
                    let context_state = external_context_state(ours, other);
                    merged.meta.insert(
                        "source".to_string(),
                        Value::String(if receipt_ok && context_state.is_none() { "internal+external" } else { "internal" }.to_string()),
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
                    merged.meta.insert(
                        "external_evaluator".to_string(),
                        Value::String(external.provenance.evaluator.clone()),
                    );
                }
            }
            (false, Some(true)) => {
                let other = others.unwrap();
                if !external_receipt_verified(
                        external,
                        backend,
                        &crate::contract::ExecutionReceipt::request_digest(request),
                        &crate::contract::ExecutionReceipt::resolved_inputs_digest(&request.resolved),
                        None,
                    ) {
                    mark_external_execution(&mut merged.meta, other);
                    merged.status = BackendStatus::Undetermined;
                    merged.value = None;
                    merged.reason = Some("外部结果缺少可核验 execution receipt；保留为未验证，不直接采用".into());
                    merged.meta.insert("source".into(), Value::String("external_unverified".into()));
                    outputs.push(merged);
                    continue;
                }
                mark_external_execution(&mut merged.meta, other);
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
                    Value::String(format!("external:{backend}")),
                );
                merged.meta.insert(
                    "external_evaluator".to_string(),
                    Value::String(external.provenance.evaluator.clone()),
                );
                if let Some(elapsed) = external.provenance.elapsed_ms {
                    merged
                        .meta
                        .insert("external_elapsed_ms".to_string(), Value::from(elapsed));
                }
                adopted += 1;
            }
            (false, Some(false)) => {
                let other = others.unwrap();
                if rank(&other.status) > rank(&ours.status) {
                    merged.status = other.status.clone();
                }
                merged.value = None;
                merged.reason = Some(format!(
                    "内部（{}）：{}；外部 `{backend}`（{}）：{}",
                    ours.status.as_str(),
                    ours.reason.as_deref().unwrap_or("-"),
                    other.status.as_str(),
                    other.reason.as_deref().unwrap_or("-")
                ));
                merged
                    .meta
                    .insert("source".to_string(), Value::String("none".to_string()));
            }
            (true, Some(false)) => {
                merged
                    .meta
                    .insert("source".to_string(), Value::String("internal".to_string()));
            }
            (true, None) => {
                merged
                    .meta
                    .insert("source".to_string(), Value::String("internal".to_string()));
            }
            (false, None) => {
                merged
                    .meta
                    .insert("source".to_string(), Value::String("none".to_string()));
            }
        }
        outputs.push(merged);
    }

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
    let mut needs: Vec<NeedsBackend> = Vec::new();
    let mut seen = BTreeSet::new();
    for item in internal
        .result
        .provenance
        .needs_backend
        .iter()
        .chain(external.provenance.needs_backend.iter())
    {
        if resolved_nodes.contains(item.node.as_str()) {
            continue;
        }
        if seen.insert(item.node.clone()) {
            needs.push(item.clone());
        }
    }

    let elapsed = internal
        .result
        .provenance
        .elapsed_ms
        .unwrap_or(0)
        .saturating_add(
            external_elapsed_ms
                .or(external.provenance.elapsed_ms)
                .unwrap_or(0),
        );
    let mut meta = Map::new();
    meta.insert("backend".to_string(), Value::String(backend.to_string()));
    meta.insert(
        "external_status".to_string(),
        Value::String(external.status.as_str().to_string()),
    );
    meta.insert("adopted_outputs".to_string(), Value::from(adopted));
    meta.insert(
        "disagreements".to_string(),
        Value::Array(disagreements.iter().cloned().map(Value::String).collect()),
    );
    let status = ComputationResult::status_of(&outputs);
    let result = ComputationResult {
        schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
        computation: computation.id.clone(),
        status,
        outputs,
        provenance: EvaluationProvenance {
            evaluator: format!("{}+exec", internal.result.provenance.evaluator),
            elapsed_ms: Some(elapsed),
            nodes_total: internal.result.provenance.nodes_total,
            nodes_evaluated: resolved_nodes.len() as u64,
            needs_backend: needs,
            receipt: None,
            meta: Map::new(),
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

pub(crate) fn rank(status: &BackendStatus) -> u8 {
    match status {
        BackendStatus::Error => 3,
        BackendStatus::NeedsBackend | BackendStatus::Undetermined => 2,
        BackendStatus::Missing => 1,
        BackendStatus::Ok => 0,
        BackendStatus::Other(_) => 3,
    }
}

/// 两条 ok 结果是否是同一个解。
///
/// 形态必须相同：点值按数值容差比较，集合 / 锥按逐元素比较（顺序参与身份），
/// 区间按端点比较；区域没有可枚举载荷，形态一致即视为同一「不可枚举」结论。
pub(crate) fn shape_agree(left: &OutputResult, right: &OutputResult) -> bool {
    if left.kind != right.kind {
        return false;
    }
    match left.kind {
        crate::value::ValueKind::Point => values_agree(left.value.as_ref(), right.value.as_ref()),
        crate::value::ValueKind::Set | crate::value::ValueKind::Cone => {
            left.values.len() == right.values.len()
                && left
                    .values
                    .iter()
                    .zip(&right.values)
                    .all(|(left, right)| json_agree(left, right))
        }
        crate::value::ValueKind::Interval => match (left.min, left.max, right.min, right.max) {
            (Some(a), Some(b), Some(c), Some(d)) => number_agree(a, c) && number_agree(b, d),
            _ => false,
        },
        crate::value::ValueKind::Region => true,
        crate::value::ValueKind::Other(_) => false,
    }
}

fn values_agree(left: Option<&Value>, right: Option<&Value>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => json_agree(left, right),
        (None, None) => true,
        _ => false,
    }
}

fn json_agree(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => number_agree(a, b),
            _ => a == b,
        },
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| json_agree(a, b))
        }
        _ => left == right,
    }
}

fn number_agree(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1.0)
}

pub(crate) fn display_shape(item: &OutputResult) -> String {
    match &item.kind {
        crate::value::ValueKind::Point => item
            .value
            .as_ref()
            .map(|value| format!("point({value})"))
            .unwrap_or_else(|| "point(<missing>)".to_string()),
        crate::value::ValueKind::Set => format!("set({:?})", item.values),
        crate::value::ValueKind::Interval => format!(
            "interval[{}, {}]",
            item.min.unwrap_or(f64::NAN),
            item.max.unwrap_or(f64::NAN)
        ),
        crate::value::ValueKind::Cone => format!("cone({:?})", item.values),
        crate::value::ValueKind::Region => format!(
            "region({})",
            item.reason.as_deref().unwrap_or("<missing reason>")
        ),
        crate::value::ValueKind::Other(name) => format!("{}", name.as_str()),
    }
}
