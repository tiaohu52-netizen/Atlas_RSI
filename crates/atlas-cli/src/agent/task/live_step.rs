//! A saved step can inherit a resident-model boundary from a preceding observed result.

use atlas_assembly::{InputValue, TypedValue};
use atlas_core::cooperative_edit::{
    CooperativeStudy, SCHEMA_COOPERATIVE_EDIT_REPORT, SCHEMA_COOPERATIVE_EDIT_STUDY,
};
use atlas_core::cooperative_patch::{CooperativePatch, SCHEMA_COOPERATIVE_PATCH};
use schemars::JsonSchema;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

use super::{Action, Step, StepStatus, Task};
use crate::{agent::live::LiveCall, Fault};

/// A saved task may take a study from any typed Atlas binding. An immediate
/// resident call always takes the already materialized study.
#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(untagged)]
pub(in crate::agent) enum TaskInput<T> {
    Inline(Box<T>),
    Bound(InputValue),
}

pub(in crate::agent) type DeferredCall =
    LiveCall<Option<String>, Option<u64>, TaskInput<CooperativeStudy>, TaskInput<CooperativePatch>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::agent) enum Receipt {
    Boundary,
    Study,
    Patch,
}

impl Receipt {
    pub(in crate::agent) fn output(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Boundary => None,
            Self::Study => Some(("cooperation", SCHEMA_COOPERATIVE_EDIT_REPORT)),
            Self::Patch => Some(("patch", SCHEMA_COOPERATIVE_PATCH)),
        }
    }
}

/// Extract the typed artifact only from a completed generating action. A skipped conditional
/// adoption still has a boundary, and deliberately has no patch to bind.
pub(in crate::agent) fn take_output(
    action: &Action,
    state: &mut Value,
) -> Result<Option<TypedValue>, Fault> {
    if state["adoption"]["status"] == "skipped" {
        return Ok(None);
    }
    let Some((field, schema)) = receipt(action).and_then(Receipt::output) else {
        return Ok(None);
    };
    let value = state
        .as_object_mut()
        .and_then(|s| s.remove(field))
        .filter(|v| v["schema"] == schema)
        .ok_or_else(|| Fault::Runtime(format!("在线回执缺少已确认的 {schema}")))?;
    Ok(Some(TypedValue {
        schema: schema.into(),
        value,
    }))
}

pub(in crate::agent) fn input_binding(
    request: &Value,
) -> Result<Option<(&'static str, InputValue)>, Fault> {
    let (field, schema) = match request["action"].as_str() {
        Some("cooperate") => ("study", SCHEMA_COOPERATIVE_EDIT_STUDY),
        Some("restore") => ("patch", SCHEMA_COOPERATIVE_PATCH),
        _ => return Ok(None),
    };
    if request[field].get("kind").is_none() {
        return Ok(None);
    }
    let binding: InputValue = parse(&request[field])?;
    if binding.declared_schema() != schema {
        return Err(Fault::Usage(format!("{field} 绑定需要 {schema}")));
    }
    Ok(Some((field, binding)))
}

pub(in crate::agent) fn require_ephemeral_request(request: &Value) -> Result<(), Fault> {
    if request.get("op").and_then(Value::as_str) == Some("live") {
        return Err(Fault::Usage(
            "在线会话必须使用 kind=live。kind=worker 的进程在单步结束时退出".into(),
        ));
    }
    Ok(())
}

fn parse<T: DeserializeOwned>(request: &Value) -> Result<T, Fault> {
    serde_json::from_value(request.clone())
        .map_err(|e| Fault::Usage(format!("在线会话请求有误：{e}")))
}

fn inherited_fields(call: &DeferredCall) -> Result<&'static [(&'static str, &'static str)], Fault> {
    match call {
        LiveCall::Status { .. } | LiveCall::Parameters { .. } => Ok(&[("session", "/session")]),
        LiveCall::Step { .. }
        | LiveCall::Peek { .. }
        | LiveCall::Research { .. }
        | LiveCall::Probe { .. }
        | LiveCall::Edit { .. }
        | LiveCall::Handoff { .. }
        | LiveCall::Cooperate { .. }
        | LiveCall::Adopt { .. }
        | LiveCall::Restore { .. }
        | LiveCall::Close { .. } => Ok(&[
            ("session", "/session"),
            ("expected_revision", "/revision"),
            ("expected_position", "/position"),
        ]),
        LiveCall::List | LiveCall::Open { .. } => Err(Fault::Usage(
            "open 和 list 请求不接受前一步会话绑定 after".into(),
        )),
    }
}

pub(in crate::agent) fn receipt(action: &Action) -> Option<Receipt> {
    let Action::Live { request, .. } = action else {
        return None;
    };
    match request["action"].as_str()? {
        "cooperate" => Some(Receipt::Study),
        "adopt" if request["save_patch"] == true => Some(Receipt::Patch),
        "open" | "status" | "parameters" | "peek" | "step" | "edit" | "research" | "probe" | "handoff"
        | "adopt" | "restore" => Some(Receipt::Boundary),
        _ => None,
    }
}

pub(in crate::agent) fn validate(
    request: &Value,
    after: Option<&str>,
    if_eligible: bool,
    earlier_receipt: impl FnOnce(&str) -> Option<Receipt>,
) -> Result<(), Fault> {
    let template: DeferredCall = parse(request)?;
    if matches!(
        &template,
        LiveCall::Open {
            fingerprint_chunk_bytes: Some(0),
            ..
        }
    ) {
        return Err(Fault::Usage("fingerprint_chunk_bytes 必须为正".into()));
    }
    if if_eligible
        && !(after.is_some() && matches!(template, LiveCall::Adopt { proposal: None, .. }))
    {
        return Err(Fault::Usage(
            "if_eligible 需要 adopt 从 after 的试算回执继承 proposal".into(),
        ));
    }
    if let LiveCall::Cooperate {
        study: TaskInput::Inline(study),
        ..
    } = &template
    {
        if study.schema != SCHEMA_COOPERATIVE_EDIT_STUDY {
            return Err(Fault::Usage(format!(
                "study 需要 {SCHEMA_COOPERATIVE_EDIT_STUDY}"
            )));
        }
    }
    if let LiveCall::Restore {
        patch, max_bytes, ..
    } = &template
    {
        if *max_bytes == 0
            || matches!(patch, TaskInput::Inline(v) if v.schema!=SCHEMA_COOPERATIVE_PATCH)
        {
            return Err(Fault::Usage(format!(
                "restore 需要 {SCHEMA_COOPERATIVE_PATCH} 和正的 max_bytes"
            )));
        }
    }
    if let LiveCall::Adopt { proposal, .. } = &template {
        if request.get("proposal").is_some()
            && proposal.as_deref().map_or(true, |p| p.trim().is_empty())
        {
            return Err(Fault::Usage(
                "adopt 需要非空的提案标识，继承时应省略 proposal".into(),
            ));
        }
    }
    if let Some(id) = after {
        let source = earlier_receipt(id);
        if source.is_none() {
            return Err(Fault::Usage(format!(
                "after 必须引用之前产生在线会话状态的步骤：{id}"
            )));
        }
        if matches!(&template, LiveCall::Adopt { proposal: None, .. })
            && source != Some(Receipt::Study)
        {
            return Err(Fault::Usage(
                "adopt 继承 proposal 时，after 必须指向 cooperate 步骤".into(),
            ));
        }
        for &(field, _) in inherited_fields(&template)? {
            if request.get(field).is_some_and(Value::is_null) {
                return Err(Fault::Usage(format!(
                    "请求中的 {field} 为 null，要继承该字段须省略它"
                )));
            }
        }
    } else {
        parse::<LiveCall<String, u64, TaskInput<CooperativeStudy>, TaskInput<CooperativePatch>>>(
            request,
        )?;
    }
    Ok(())
}

pub(in crate::agent) fn prior_receipt(step: &Step) -> Option<Receipt> {
    step.next
        .as_ref()
        .or_else(|| step.attempts.last().map(|attempt| &attempt.request))
        .and_then(|step| receipt(&step.action))
}

pub(in crate::agent) fn observed_before(
    task: &Task,
    current: &str,
    id: &str,
) -> Result<Option<Value>, Fault> {
    let attempt = task
        .steps
        .iter()
        .take_while(|step| step.id != current)
        .find(|step| step.id == id)
        .and_then(|step| step.attempts.last())
        .filter(|attempt| {
            attempt.status == StepStatus::Ready && receipt(&attempt.request.action).is_some()
        });
    attempt.map(|attempt| attempt.value()).transpose()
}

pub(in crate::agent) fn bind(request: &Value, observed: Option<&Value>) -> Result<LiveCall, Fault> {
    let Some(state) = observed else {
        return parse(request);
    };
    let template: DeferredCall = parse(request)?;
    let mut bound = request.clone();
    for &(field, source) in inherited_fields(&template)? {
        let prior = state
            .pointer(source)
            .filter(|v| !v.is_null())
            .ok_or_else(|| Fault::Runtime(format!("前一步在线回执缺少 {source}")))?;
        if bound.get(field).is_some_and(|provided| provided != prior) {
            return Err(Fault::Usage(format!(
                "请求中的 {field} 与前一步在线回执的 {source} 冲突"
            )));
        }
        bound[field] = prior.clone();
    }
    if matches!(template, LiveCall::Adopt { .. }) {
        let selected = state
            .pointer("/cooperation/proposal")
            .and_then(Value::as_str);
        match (request.get("proposal"), selected) {
            (Some(explicit), Some(id)) if explicit != id => {
                return Err(Fault::Usage("提案标识与指定试算步骤的回执不一致".into()));
            }
            (None, Some(id)) if state["cooperation"]["status"] == "eligible" => {
                bound["proposal"] = Value::from(id);
            }
            (None, _) => return Err(Fault::Usage("指定的试算回执没有可采纳的提案".into())),
            (Some(_), None) if state.get("cooperation").is_some() => {
                return Err(Fault::Usage("指定的试算回执没有可采纳的提案".into()));
            }
            _ => {}
        }
    }
    parse(&bound)
}

/// A skipped adoption is still a successful current-boundary observation. A racing
/// client or a dead session may invalidate the proposed boundary even after rejection.
pub(in crate::agent) fn skipped_adoption(
    request: &Value,
    prior: &Value,
    mut current: Value,
) -> Result<Value, Fault> {
    if request["action"] != "adopt"
        || prior["cooperation"]["status"] != "rejected"
        || !prior["cooperation"]["proposal"].is_null()
        || request.get("proposal").is_some()
    {
        return Err(Fault::Usage("条件采纳缺少匹配的拒绝回执".into()));
    }
    for (field, source) in [
        ("session", "session"),
        ("expected_revision", "revision"),
        ("expected_position", "position"),
    ] {
        if request.get(field).is_some_and(|v| v != &prior[source]) {
            return Err(Fault::Usage(format!("条件采纳的 {field} 与试算回执冲突")));
        }
    }
    for field in ["session", "model", "revision", "position", "tokens"] {
        if prior.get(field).is_none() || current.get(field) != prior.get(field) {
            return Err(Fault::Runtime("条件采纳的会话边界已改变".into()));
        }
    }
    for field in [
        "prompt_length",
        "base_model_digest",
        "weight_digest_kind",
        "weight_chain",
    ] {
        if current.get(field) != prior.get(field) {
            return Err(Fault::Runtime(
                "条件采纳的模型指纹或上下文边界已改变".into(),
            ));
        }
    }
    current["adoption"] = serde_json::json!({"status":"skipped","reason":"rejected",
        "study_id":prior["cooperation"]["study_id"]});
    Ok(current)
}

#[cfg(test)]
mod tests;
