//! `inquiry.answer` 与 `inquiry.refine`：把执行回执合成部分答案，或如实写下
//! `needs_backend` / `undetermined`。计划里的预测永不升级为证据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

use crate::{
    same_source, Binding, Inquiry, InquiryPlan, InquiryRequest, Issue, Observation, SCHEMA_ANSWER,
    SCHEMA_INQUIRY,
};

/// 一个候选答案：值 + 参照 + 证据 + 溯源（Atlas 的输出四元组）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnswerCandidate {
    /// 服务的未知量名。
    pub unknown: String,
    /// 答案形态（继承未知量或问题声明）。
    pub answer_form: String,
    /// 值；缺值不会被补成 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 证据等级（来自回执声明，不是本组件推断）。
    pub evidence: String,
    /// 参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 溯源（步骤 / 端口 / 回执）。
    pub provenance: String,
    /// 产出该候选的步骤 id。
    pub step: String,
}

/// 计划预测的登记项：明确「不是证据」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PredictionRecord {
    /// 步骤 id。
    pub step: String,
    /// 预测值。
    pub value: Value,
    /// 为什么它不构成证据。
    pub note: String,
}

/// 答案（`atlas.inquiry_answer/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InquiryAnswer {
    /// 契约标识。
    pub schema: String,
    /// 问题 id。
    pub inquiry: String,
    /// 计划状态（原样带上，便于核对答案与计划的对应关系）。
    pub plan_status: String,
    /// 答案状态：`answered` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 问题定义原样保留：无后端时答案降级，但定义不消失。
    pub inquiry_definition: Inquiry,
    /// 由执行回执支撑的候选答案。
    #[serde(default)]
    pub candidates: Vec<AnswerCandidate>,
    /// 已满足的未知量。
    #[serde(default)]
    pub resolved: Vec<String>,
    /// 仍未满足的未知量。
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// 未执行的边（预算截断 / 缺后端 / 未注册）。
    #[serde(default)]
    pub unexecuted_edges: Vec<String>,
    /// 被推迟的步骤（预算截断留下的）。
    #[serde(default)]
    pub deferred_steps: Vec<String>,
    /// 缺后端导致的缺口（点名 operation）。
    #[serde(default)]
    pub needs_backend: Vec<String>,
    /// 计划预测（不构成证据）。
    #[serde(default)]
    pub predictions: Vec<PredictionRecord>,
    /// 本答案能支持到的最高证据等级；无回执时 `none`。
    pub evidence_ceiling: String,
    /// 具名缺陷与解锁条件。
    #[serde(default)]
    pub issues: Vec<Issue>,
    /// 结论边界：这份答案最多支持到哪一步说法。
    pub claim_boundary: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 回执是否满足要求证据等级：等级名单由调用方声明，本组件不含偏序。
///
/// `predicted` 一律不满足任何要求——设计硬规则「计划里的预测不得当证据」。
fn evidence_counts(evidence: &str, acceptable: &[String], fallback: &str) -> bool {
    if evidence == "predicted" {
        return false;
    }
    if acceptable.iter().any(|item| item == evidence) {
        return true;
    }
    acceptable.is_empty() && evidence == fallback
}

fn acceptable_for(inquiry: &Inquiry, unknown: &str, step: Option<&crate::PlanStep>) -> Vec<String> {
    if let Some(unknown_decl) = inquiry.unknowns.iter().find(|item| item.name == unknown) {
        if !unknown_decl.acceptable_evidence.is_empty() {
            return unknown_decl.acceptable_evidence.clone();
        }
    }
    let _ = step;
    Vec::new()
}

/// `inquiry.answer`：把回执合成答案。没有后端时保留定义并写 `needs_backend`。
pub fn answer(request: &InquiryRequest, plan: &InquiryPlan, inquiry: &Inquiry) -> InquiryAnswer {
    let mut issues: Vec<Issue> = Vec::new();
    let mut candidates: Vec<AnswerCandidate> = Vec::new();
    let mut resolved: Vec<String> = Vec::new();
    let mut unresolved: Vec<String> = Vec::new();
    let mut needs_backend: Vec<String> = Vec::new();

    let observations: Vec<&Observation> = request.observations.iter().collect();
    let predicted: Vec<PredictionRecord> = crate::plan::predictions(plan)
        .into_iter()
        .map(|(step, value)| PredictionRecord {
            step,
            value,
            note: "计划阶段的预测；未经执行，不构成证据".into(),
        })
        .collect();

    if !same_source(inquiry, plan) {
        issues.push(Issue::new(
            "plan_source_mismatch",
            "plan.inquiry",
            format!(
                "计划属于问题 `{}`，而请求里的问题是 `{}`；拒绝混用两者的证据",
                plan.inquiry, inquiry.id
            ),
            "使用与问题同源的 inquiry_plan",
        ));
        return InquiryAnswer {
            schema: SCHEMA_ANSWER.into(),
            inquiry: inquiry.id.clone(),
            plan_status: plan.status.clone(),
            status: "undetermined".into(),
            inquiry_definition: inquiry.clone(),
            candidates: Vec::new(),
            resolved: Vec::new(),
            unresolved: inquiry.unknowns.iter().map(|item| item.name.clone()).collect(),
            unexecuted_edges: plan.unexecuted_edges(),
            deferred_steps: plan.deferred_steps.clone(),
            needs_backend: Vec::new(),
            predictions: predicted,
            evidence_ceiling: "none".into(),
            issues,
            claim_boundary: "计划与问题不同源，本产物不支撑任何关于该问题的说法".into(),
            meta: request.meta.clone(),
        };
    }

    let mut evidence_grades: BTreeSet<String> = BTreeSet::new();

    for unknown in &inquiry.unknowns {
        let serving: Vec<&crate::PlanStep> = plan
            .steps
            .iter()
            .filter(|step| step.serves.as_deref() == Some(unknown.name.as_str()))
            .collect();
        if serving.is_empty() {
            unresolved.push(unknown.name.clone());
            issues.push(Issue::new(
                "unserved_unknown",
                &format!("unknowns[{}]", unknown.name),
                format!("未知量 `{}` 在计划里没有任何步骤服务", unknown.name),
                format!("给 `{}` 补一条引用已注册 operation 的步骤", unknown.name),
            ));
            continue;
        }

        let acceptable = acceptable_for(inquiry, &unknown.name, serving.first().copied());
        let mut satisfied = false;
        for step in &serving {
            let matched: Vec<&&Observation> = observations
                .iter()
                .filter(|observation| observation.step == step.id)
                .collect();
            if matched.is_empty() {
                match step.status.as_str() {
                    "needs_backend" | "unregistered_operation" => {
                        needs_backend.push(format!("{} ({})", step.operation, step.id));
                        issues.push(Issue::new(
                            "needs_backend",
                            &format!("steps[{}]", step.id),
                            format!(
                                "步骤 `{}` 引用 `{}`，目录状态 `{}`：没有可执行后端，答案不补值",
                                step.id, step.operation, step.catalog_availability
                            ),
                            step.issues
                                .first()
                                .map(|issue| issue.unlock.clone())
                                .unwrap_or_else(|| "补上该 operation 的执行后端".into()),
                        ));
                    }
                    "deferred" => issues.push(Issue::new(
                        "deferred_by_budget",
                        &format!("steps[{}]", step.id),
                        format!("步骤 `{}` 被预算截断；未知量 `{}` 仍开放", step.id, unknown.name),
                        "提高预算或降低成本；未执行的部分不补值",
                    )),
                    _ => issues.push(Issue::new(
                        "no_observation",
                        &format!("steps[{}]", step.id),
                        format!("步骤 `{}` 没有执行回执", step.id),
                        "执行该步骤并按端口提交回执",
                    )),
                }
                continue;
            }
            for observation in matched {
                let status = observation.status.as_deref().unwrap_or("unknown");
                if status != "ok" {
                    issues.push(Issue::new(
                        "observation_not_ok",
                        &format!("observations[{}:{}]", observation.step, observation.port),
                        format!("回执自报状态 `{status}`；不作为证据使用"),
                        "重跑该步骤或换后端；缺值不补 0",
                    ));
                    continue;
                }
                if observation.evidence == "predicted" {
                    issues.push(Issue::new(
                        "prediction_is_not_evidence",
                        &format!("observations[{}:{}]", observation.step, observation.port),
                        "回执证据等级是 `predicted`：预测不能回答一个需要测量的问题".to_string(),
                        "提交 measured / computed 回执",
                    ));
                    continue;
                }
                evidence_grades.insert(observation.evidence.clone());
                let usable = evidence_counts(
                    &observation.evidence,
                    &acceptable,
                    &inquiry.required_evidence,
                );
                candidates.push(AnswerCandidate {
                    unknown: unknown.name.clone(),
                    answer_form: unknown
                        .answer_form
                        .clone()
                        .unwrap_or_else(|| inquiry.answer_form.clone()),
                    value: observation.value.clone(),
                    evidence: observation.evidence.clone(),
                    reference: observation.reference.clone(),
                    provenance: format!(
                        "step:{} port:{} {}",
                        observation.step,
                        observation.port,
                        observation
                            .provenance
                            .as_ref()
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "（回执未声明溯源）".into())
                    ),
                    step: step.id.clone(),
                });
                if usable {
                    satisfied = true;
                } else {
                    issues.push(Issue::new(
                        "evidence_below_requirement",
                        &format!("observations[{}:{}]", observation.step, observation.port),
                        format!(
                            "回执证据 `{}` 不在未知量 `{}` 的可接受等级 {:?}（问题默认 `{}`）内",
                            observation.evidence,
                            unknown.name,
                            if acceptable.is_empty() {
                                vec![inquiry.required_evidence.clone()]
                            } else {
                                acceptable.clone()
                            },
                            inquiry.required_evidence
                        ),
                        "换更高证据等级的测量，或明确修改可接受等级",
                    ));
                }
            }
        }
        if satisfied {
            resolved.push(unknown.name.clone());
        } else {
            unresolved.push(unknown.name.clone());
        }
    }

    let deferred_steps: Vec<String> = plan
        .steps
        .iter()
        .filter(|step| step.status == "deferred")
        .map(|step| step.id.clone())
        .collect();
    let unexecuted_edges: Vec<String> = {
        let mut edges = plan.unexecuted_edges();
        for step in &plan.steps {
            if step.status != "planned" && !edges.iter().any(|item| item.ends_with(&step.id)) {
                let has_observation = observations
                    .iter()
                    .any(|observation| observation.step == step.id);
                if !has_observation {
                    edges.push(format!("step:{}", step.id));
                }
            }
        }
        let mut unique: BTreeSet<String> = BTreeSet::new();
        unique.extend(edges);
        unique.into_iter().collect()
    };
    needs_backend.sort();
    needs_backend.dedup();

    let all_resolved = !inquiry.unknowns.is_empty() && unresolved.is_empty();
    let status = if inquiry.unknowns.is_empty() {
        "undetermined"
    } else if all_resolved {
        "answered"
    } else if !resolved.is_empty() || !candidates.is_empty() {
        "partial"
    } else if !needs_backend.is_empty()
        || plan.status == "needs_backend"
        || plan
            .steps
            .iter()
            .any(|step| step.status == "needs_backend" || step.status == "unregistered_operation")
    {
        "needs_backend"
    } else if observations.is_empty() && !deferred_steps.is_empty() {
        "needs_backend"
    } else {
        "undetermined"
    };
    if inquiry.unknowns.is_empty() {
        issues.push(Issue::new(
            "no_unknowns",
            "unknowns",
            "问题没有未知量；无法给出「回答了什么」的答案（定义仍保留）".to_string(),
            "补充未知量",
        ));
    }

    InquiryAnswer {
        schema: SCHEMA_ANSWER.into(),
        inquiry: inquiry.id.clone(),
        plan_status: plan.status.clone(),
        status: status.into(),
        inquiry_definition: inquiry.clone(),
        candidates,
        resolved,
        unresolved,
        unexecuted_edges,
        deferred_steps,
        needs_backend,
        predictions: predicted,
        evidence_ceiling: if evidence_grades.is_empty() {
            "none".into()
        } else {
            evidence_grades.into_iter().collect::<Vec<_>>().join(",")
        },
        issues,
        claim_boundary: concat_boundary(status),
        meta: request.meta.clone(),
    }
}

fn concat_boundary(status: &str) -> String {
    match status {
        "answered" => "答案由输入声明的回执支撑，证据等级按回执；本组件不把答案升级为机制或因果结论".into(),
        "partial" => "部分未知量有回执，其余缺执行/缺预算/缺证据；缺项保留 missing，不补 0、不外推".into(),
        "needs_backend" => "问题定义完整保留；缺的是可执行后端，不是语义。补后端后应重新 answer".into(),
        _ => "没有可用回执，或回执等级不足；不猜测、不给伪精确值".into(),
    }
}

/// `inquiry.refine`：按答案的缺口精化问题。已解决的未知量转成带证据的绑定，
/// 未解决的保留并写出阻塞边；原问题定义不丢。
pub fn refine(request: &InquiryRequest, inquiry: &Inquiry, previous: &InquiryAnswer) -> Inquiry {
    let mut out = inquiry.clone();
    for (key, value) in &request.meta {
        out.meta.entry(key.clone()).or_insert_with(|| value.clone());
    }
    out.schema = SCHEMA_INQUIRY.into();
    out.revision = inquiry.revision + 1;
    out.refines = Some(inquiry.id.clone());
    out.status = Some("defined".into());

    let resolved: BTreeSet<String> = previous.resolved.iter().cloned().collect();
    let mut bindings: Vec<Binding> = inquiry.bindings.clone();
    for candidate in &previous.candidates {
        if !resolved.contains(&candidate.unknown) {
            continue;
        }
        let Some(reference) = candidate.value.as_ref() else {
            continue;
        };
        bindings.push(Binding {
            role: format!("resolved:{}", candidate.unknown),
            reference: format!(
                "{}#{}/{}",
                candidate.unknown, candidate.evidence, candidate.provenance
            ),
            schema: reference.as_str().map(str::to_string),
        });
    }
    out.bindings = bindings;

    out.unknowns = inquiry
        .unknowns
        .iter()
        .filter(|unknown| !resolved.contains(&unknown.name))
        .cloned()
        .collect();

    let mut issues: Vec<Issue> = previous
        .issues
        .iter()
        .filter(|issue| {
            matches!(
                issue.code.as_str(),
                "needs_backend"
                    | "deferred_by_budget"
                    | "unserved_unknown"
                    | "unregistered_operation"
                    | "evidence_below_requirement"
            )
        })
        .cloned()
        .collect();
    issues.push(Issue::new(
        "refined_from_answer",
        "revision",
        format!(
            "本修订由答案状态 `{}` 生成：保留 {} 个未解决未知量，转写 {} 个已解决项为绑定",
            previous.status,
            out.unknowns.len(),
            resolved.len()
        ),
        "继续执行前不需要重新定义问题",
    ));
    out.issues = issues;

    // 步骤：只保留仍服务未解决未知量的；被丢掉的原步骤名写进 meta，定义不消失。
    let still_served: BTreeSet<String> = out.unknowns.iter().map(|item| item.name.clone()).collect();
    let kept: Vec<_> = inquiry
        .steps
        .iter()
        .filter(|step| {
            step.serves
                .as_ref()
                .map(|name| still_served.contains(name))
                .unwrap_or(true)
        })
        .cloned()
        .collect();
    let dropped: Vec<String> = inquiry
        .steps
        .iter()
        .filter(|step| !kept.iter().any(|item| item.id == step.id))
        .map(|step| step.id.clone())
        .collect();
    out.steps = kept;
    if !dropped.is_empty() {
        out.meta.insert(
            "steps_retired_by_refine".into(),
            Value::Array(dropped.into_iter().map(Value::String).collect()),
        );
        out.meta.insert(
            "steps_retired_note".into(),
            Value::String(
                "这些步骤服务的未知量已由带证据的绑定回答；原步骤 id 保留在此，删除组件不丢历史".to_string(),
            ),
        );
    }
    out.meta.insert(
        "refine_from_answer_status".into(),
        Value::String(previous.status.clone()),
    );
    out
}

/// 请求信封里的答案入口校验：缺 plan 或缺 inquiry 时点名需要什么，而不是当作空答案。
pub fn missing_answer_inputs(request: &InquiryRequest) -> Option<Vec<&'static str>> {
    let mut missing = Vec::new();
    if request.inquiry.is_none() {
        missing.push("inquiry");
    }
    if request.plan.is_none() {
        missing.push("plan");
    }
    if missing.is_empty() {
        None
    } else {
        Some(missing)
    }
}
