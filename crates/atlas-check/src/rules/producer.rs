//! Python 生产者产物的语义 lint：`operation_result` / `composition_result` /
//! `capture_result` / `traj_trace`。
//!
//! 这四类此前在 Rust 侧只有**契约层**（必填字段 / 类型），没有 lint 规则：也就是说
//! 一份「形状合法但口径自相矛盾」的产物会被 `atlas check` 放行。这里补的是 schema
//! 说不了的**成对关系**，让既有校验入口真正消费 Python / 组装层产出的语义。
//!
//! 边界（刻意遵守）：
//! * 必填缺失、类型不对是契约层的活，这里不重复报，也不猜一份「大概像」的产物；
//! * 只按 `kind` 与 schema 字段名判定，不认任何实验名、目录名、脚本名
//!   （ATLAS.md 禁止项 2/4）；
//! * `0.0` 是合法观测值，不是「缺失补零」——只在 `status=missing` 时禁止数值；
//! * 未知 `status` 不判违规，避免把开放取值域收窄成白名单（判据一）。

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_OPERATION_RESULT: &str = "operation_result.status_matches_payload";
pub(crate) const TH_OPERATION_RESULT: &str =
    "status=error 且 issues 为空的文档数必须 ≤ 0；status=ready 且 output 缺失的文档数必须 ≤ 0；issues 缺 code/unlock 的条数必须 ≤ 0";
pub(crate) const FIX_OPERATION_RESULT: &str =
    "error 逐条写清 code 与 unlock 且不夹带 output；ready 必须给出 output；不要在失败文档里夹带结果";

pub(crate) const ID_COMPOSITION_RESULT: &str = "composition_result.complete_matches_steps";
pub(crate) const TH_COMPOSITION_RESULT: &str =
    "complete=true 且存在非 ready 步骤的组合数必须 ≤ 0；步骤 id 重复的条数必须 ≤ 0；complete=true 且 outputs 为空的组合数必须 ≤ 0";
pub(crate) const FIX_COMPOSITION_RESULT: &str =
    "把失败步骤记进 issues 并置 complete=false，或补齐该步输出；步骤 id 保持唯一";

pub(crate) const ID_CAPTURE_RESULT: &str = "capture_result.status_matches_payload";
pub(crate) const TH_CAPTURE_RESULT: &str =
    "status=missing 且 summary 带数值的条数必须 ≤ 0；status=observed 且 summary 与 payload 都为空的条数必须 ≤ 0";
pub(crate) const FIX_CAPTURE_RESULT: &str =
    "缺值只写 missing 原因，不补 0/NaN；观测到值就如实给出 summary 或 payload";

pub(crate) const ID_TRAJ_TRACE: &str = "traj_trace.step_order_and_evidence_level";
pub(crate) const TH_TRAJ_TRACE: &str =
    "step 号非严格递增的相邻对数必须 ≤ 0；synthetic=true 却自称 real_evidence 的轨迹数必须 ≤ 0";
pub(crate) const FIX_TRAJ_TRACE: &str =
    "按 step 升序重排轨迹；合成轨迹明确标注 synthetic-only，不升级为 real_evidence";

fn wrap(id: &str, threshold: &str, remediation: &str, messages: Vec<String>) -> Vec<Violation> {
    messages
        .into_iter()
        .map(|message| violation(id, threshold, remediation, &message))
        .collect()
}

fn object<'a>(artifact: &'a Value, key: &str) -> Option<&'a serde_json::Map<String, Value>> {
    artifact.get(key).and_then(Value::as_object)
}

fn text<'a>(artifact: &'a Value, key: &str) -> &'a str {
    artifact.get(key).and_then(Value::as_str).unwrap_or("")
}

/// 操作结果：失败必须带可行动的缺口说明，成功必须带结果，二者不得混用。
pub(crate) fn check_operation_result(artifact: &Value) -> Vec<Violation> {
    let status = text(artifact, "status");
    if status.is_empty() {
        return Vec::new(); // 契约层管必填
    }
    let mut messages = Vec::new();
    let issues = artifact.get("issues").and_then(Value::as_array);
    if status == "error" {
        if issues.map(|items| items.is_empty()).unwrap_or(true) {
            messages.push("status=error 但 issues 为空：失败没有说明缺什么".to_string());
        }
        for (index, issue) in issues.into_iter().flatten().enumerate() {
            for field in ["code", "unlock"] {
                if text(issue, field).is_empty() {
                    messages.push(format!("issues[{index}] 缺 {field}"));
                }
            }
        }
        if artifact.get("output").is_some() {
            messages.push("status=error 却夹带 output：失败文档不许冒充结果".to_string());
        }
    } else if status == "ready" {
        if artifact.get("output").is_none() {
            messages.push("status=ready 但缺 output".to_string());
        }
        if issues.map(|items| !items.is_empty()).unwrap_or(false) {
            messages.push("status=ready 却带 issues：成功与失败口径混用".to_string());
        }
    }
    let component = artifact
        .get("provenance")
        .map(|p| text(p, "component"))
        .unwrap_or("");
    if component.is_empty() {
        messages.push("provenance.component 为空：结果指不回生产者".to_string());
    }
    wrap(ID_OPERATION_RESULT, TH_OPERATION_RESULT, FIX_OPERATION_RESULT, messages)
}

/// 组合结果：`complete` 是声明，必须由每一步的真实状态支撑。
pub(crate) fn check_composition_result(artifact: &Value) -> Vec<Violation> {
    let Some(steps) = artifact.get("steps").and_then(Value::as_array) else {
        return Vec::new(); // 契约层管必填
    };
    let complete = artifact.get("complete").and_then(Value::as_bool).unwrap_or(false);
    let mut messages = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (index, step) in steps.iter().enumerate() {
        let id = text(step, "id");
        if !id.is_empty() && !seen.insert(id.to_string()) {
            messages.push(format!("steps[{index}].id 重复：{id}"));
        }
        if complete {
            let status = step
                .get("result")
                .map(|r| text(r, "status"))
                .unwrap_or("");
            if status != "ready" {
                messages.push(format!(
                    "complete=true 但 steps[{index}].result.status={status:?}"
                ));
            }
        }
    }
    if complete {
        // `outputs` 在契约里是 object（按 step id 索引）；历史上也有 array 形态的
        // 产物，两种都认，但不把「不是 array」当成空（禁止项 1：不缩窄合法形态）。
        let empty_outputs = match artifact.get("outputs") {
            None => true,
            Some(Value::Object(items)) => items.is_empty(),
            Some(Value::Array(items)) => items.is_empty(),
            Some(_) => false,
        };
        if empty_outputs {
            messages.push("complete=true 但 outputs 为空".to_string());
        }
    }
    wrap(ID_COMPOSITION_RESULT, TH_COMPOSITION_RESULT, FIX_COMPOSITION_RESULT, messages)
}

/// 抽头结果：缺失就是缺失，不许用数值冒充；观测到值就必须给出内容。
pub(crate) fn check_capture_result(artifact: &Value) -> Vec<Violation> {
    let status = text(artifact, "status");
    if status.is_empty() {
        return Vec::new();
    }
    let mut messages = Vec::new();
    let summary_numbers = object(artifact, "summary")
        .map(|m| m.values().any(Value::is_number))
        .unwrap_or(false);
    if status == "missing" && summary_numbers {
        messages.push("status=missing 但 summary 带数值：缺值被补成了数".to_string());
    }
    if status == "observed" {
        let has_summary = object(artifact, "summary")
            .map(|m| !m.is_empty())
            .unwrap_or(false);
        let has_payload = object(artifact, "payload")
            .map(|m| !m.is_empty())
            .unwrap_or(false);
        if !has_summary && !has_payload {
            messages.push("status=observed 但 summary 与 payload 都为空".to_string());
        }
    }
    if let Some(digest) = artifact.get("digest") {
        if digest.as_str().unwrap_or("").is_empty() {
            messages.push("digest 存在但不是非空字符串".to_string());
        }
    }
    wrap(ID_CAPTURE_RESULT, TH_CAPTURE_RESULT, FIX_CAPTURE_RESULT, messages)
}

/// 轨迹：步序是身份的一部分；合成证据不得自称真实证据。
pub(crate) fn check_traj_trace(artifact: &Value) -> Vec<Violation> {
    let Some(steps) = artifact.get("steps").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut messages = Vec::new();
    let mut previous: Option<i64> = None;
    for (index, step) in steps.iter().enumerate() {
        let Some(current) = step.get("step").and_then(Value::as_i64) else {
            continue; // 契约层管类型
        };
        if previous.map(|p| current <= p).unwrap_or(false) {
            messages.push(format!("steps[{index}].step={current} 未严格大于前一步"));
        }
        previous = Some(current);
    }
    if artifact.get("synthetic").and_then(Value::as_bool).unwrap_or(false) {
        let claims = [
            text(artifact, "evidence_level"),
            artifact.get("meta").map(|m| text(m, "evidence_level")).unwrap_or(""),
        ];
        if claims.iter().any(|level| level.contains("real_evidence")) {
            messages.push("synthetic=true 却声明 real_evidence".to_string());
        }
    }
    wrap(ID_TRAJ_TRACE, TH_TRAJ_TRACE, FIX_TRAJ_TRACE, messages)
}

#[cfg(test)]
mod tests;
