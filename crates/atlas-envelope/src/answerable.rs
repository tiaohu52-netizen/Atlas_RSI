//! Declared answerability: check an evidence summary against an envelope.
//!
//! The checker verifies declared preconditions, not statistical sufficiency.
//! A passing result says "this declaration is satisfied by this evidence";
//! it never says the summary contains every fact about the model.

use crate::contract::*;
use crate::schema::{
    SCHEMA_ANSWERABLE_ENVELOPE, SCHEMA_ANSWERABLE_REQUEST, SCHEMA_EVIDENCE_ASSESSMENT,
    SCHEMA_EVIDENCE_SUMMARY,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// Assess one envelope against one evidence summary.
pub fn assess(request: &AnswerableRequest) -> Result<EvidenceAssessment, String> {
    if request.schema != SCHEMA_ANSWERABLE_REQUEST {
        return Err(format!(
            "request schema 应为 {SCHEMA_ANSWERABLE_REQUEST}，得到 {}",
            request.schema
        ));
    }
    if request.envelope.schema != SCHEMA_ANSWERABLE_ENVELOPE {
        return Err(format!(
            "envelope schema 应为 {SCHEMA_ANSWERABLE_ENVELOPE}，得到 {}",
            request.envelope.schema
        ));
    }
    if request.evidence.schema != SCHEMA_EVIDENCE_SUMMARY {
        return Err(format!(
            "evidence schema 应为 {SCHEMA_EVIDENCE_SUMMARY}，得到 {}",
            request.evidence.schema
        ));
    }
    let mut requirement_ids = BTreeSet::new();
    let mut identity_ids = BTreeSet::new();
    for requirement in &request.envelope.requirements {
        if !requirement_ids.insert(requirement.id.clone()) {
            return Err(format!("requirement id 重复：{}", requirement.id));
        }
        if !identity_ids.insert(requirement.identity.id.clone()) {
            return Err(format!(
                "requirement 的统计量 id 重复：{}",
                requirement.identity.id
            ));
        }
    }
    if request.envelope.requirements.is_empty() {
        return Err("envelope 没有任何 requirement；空声明不能回答任何问题".into());
    }
    // 谓词只能引用已声明的统计量。引用没声明的名字是声明错误，不是「无法判定」。
    let mut referenced = BTreeSet::new();
    collect_refs(&request.envelope.predicate, &mut referenced);
    for statistic in &referenced {
        if !identity_ids.contains(statistic) {
            return Ok(invalid(
                request,
                format!("谓词引用了未声明的统计量 `{statistic}`"),
            ));
        }
    }
    let mut stats: BTreeMap<&str, &StatisticValue> = BTreeMap::new();
    for value in &request.evidence.statistics {
        if stats
            .insert(value.identity.id.as_str(), value)
            .is_some()
        {
            return Err(format!(
                "证据里的统计量 id 重复：{}；同一条证据不能声明两次",
                value.identity.id
            ));
        }
    }
    let mut satisfied = Vec::new();
    let mut missing = Vec::new();
    let mut blocked = Vec::new();
    let mut optional_missing = Vec::new();
    let mut optional_blocked = Vec::new();
    // 通过要求的统计量 id：数值谓词只能用它，缺失或未通过要求的读数不能算出「真」。
    let mut usable = BTreeSet::new();
    for requirement in &request.envelope.requirements {
        let value = stats.get(requirement.identity.id.as_str()).copied();
        // `Some(false)` = 证据里没有这条统计量；`Some(true)` = 在场但不满足声明的要求。
        let mut issue: Option<bool> = None;
        if let Some(value) = value {
            if requirement_holds(requirement, value) {
                satisfied.push(requirement.id.clone());
                usable.insert(value.identity.id.clone());
            } else {
                issue = Some(true);
            }
        } else {
            issue = Some(false);
        }
        if let Some(blocked_issue) = issue {
            if requirement.required {
                if blocked_issue {
                    blocked.push(requirement.id.clone());
                } else {
                    missing.push(requirement.id.clone());
                }
            } else if blocked_issue {
                optional_blocked.push(requirement.id.clone());
            } else {
                optional_missing.push(requirement.id.clone());
            }
            continue;
        }
    }
    let (verdict, trace) = evaluate(&request.envelope.predicate, &stats, &usable);
    let status = if verdict == Verdict::Invalid {
        EvidenceStatus::Invalid
    } else if !missing.is_empty() || !blocked.is_empty() {
        EvidenceStatus::Insufficient
    } else {
        match verdict {
            Verdict::True => EvidenceStatus::Answerable,
            Verdict::False => EvidenceStatus::Insufficient,
            Verdict::Unknown => EvidenceStatus::Undetermined,
            Verdict::Invalid => EvidenceStatus::Invalid,
        }
    };
    Ok(EvidenceAssessment {
        request: request.clone(),
        schema: SCHEMA_EVIDENCE_ASSESSMENT.into(),
        id: format!("{}.assessment", request.id),
        envelope: request.envelope.id.clone(),
        status,
        satisfied,
        missing,
        blocked,
        optional_missing,
        optional_blocked,
        predicate_trace: trace,
        caveat: "声明级充分性：检查的是 envelope 自己声明的统计量与谓词，\
                 不是对模型全部信息的统计充分性证明；越界问题必须重新声明。"
            .into(),
        provenance: json!({
            "component": "envelope",
            "operation": "envelope.assess",
            "envelope": request.envelope.id,
            "evidence": request.evidence.id,
            "evidence_model": request.evidence.model,
            "assumptions": request.envelope.assumptions,
            "invalidation": request.envelope.invalidation,
        }),
    })
}

/// 一条在场的读数是否满足该要求声明的全部内容：身份、状态、精度、截断。
///
/// 任何一项不符都算「不满足」，调用方会把它读成 `blocked`；这里没有静默放行，
/// 也没有「看起来差不多就算过」。
fn requirement_holds(requirement: &StatisticRequirement, value: &StatisticValue) -> bool {
    if !identity_matches(&requirement.identity, &value.identity) {
        return false;
    }
    if !requirement
        .accepted_statuses
        .iter()
        .any(|status| status == &value.status)
    {
        return false;
    }
    if !precision_holds(requirement, value) {
        return false;
    }
    if let Some(truncation) = &requirement.truncation {
        if value.truncation.as_deref() != Some(truncation.as_str()) {
            return false;
        }
    }
    true
}

/// `min_precision`：证据必须声明不确定度、单位与要求可比、且不超过声明值。
///
/// 没声明精度要求时不检查（返回 `true`）；声明了要求而证据没声明不确定度时一律
/// 不满足——缺元数据不能冒充「足够精确」。
fn precision_holds(requirement: &StatisticRequirement, value: &StatisticValue) -> bool {
    let Some(precision) = &requirement.min_precision else {
        return true;
    };
    let Some(uncertainty) = value.uncertainty else {
        return false;
    };
    if !uncertainty.is_finite() {
        return false;
    }
    if let Some(unit) = &precision.unit {
        let Some(declared) = &value.identity.unit else {
            return false;
        };
        if !units_comparable(unit, declared) {
            return false;
        }
    }
    uncertainty <= precision.value
}

/// 声明身份与实际读数是否同一条统计量。
///
/// 声明出来的维度必须一致；没声明的维度不限制。模型内容身份按内容比较，
/// 任一未知即不匹配——「不知道是不是同一个模型」不能算作匹配。
fn identity_matches(required: &StatisticIdentity, actual: &StatisticIdentity) -> bool {
    let pairs = [
        (Some(&required.quantity), Some(&actual.quantity)),
        (required.unit.as_ref(), actual.unit.as_ref()),
        (required.estimator.as_ref(), actual.estimator.as_ref()),
        (required.scope.as_ref(), actual.scope.as_ref()),
        (required.pathway.as_ref(), actual.pathway.as_ref()),
        (required.condition.as_ref(), actual.condition.as_ref()),
    ];
    for (want, got) in pairs {
        if let Some(want) = want {
            if got != Some(want) {
                return false;
            }
        }
    }
    match (&required.model, &actual.model) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(want), Some(got)) => want.same_content(got),
    }
}

/// 收集谓词引用到的统计量 id。
fn collect_refs(predicate: &Predicate, out: &mut BTreeSet<String>) {
    match predicate {
        Predicate::Has { statistic } | Predicate::StatusIs { statistic, .. } => {
            out.insert(statistic.clone());
        }
        Predicate::Compare { statistic, .. } => {
            out.insert(statistic.clone());
        }
        Predicate::All { items } | Predicate::Any { items } => {
            for item in items {
                collect_refs(item, out);
            }
        }
        Predicate::Not { item } => collect_refs(item, out),
    }
}

/// 谓词引用了未声明统计量时的产物：`invalid`，并说明是哪一层声明错了。
fn invalid(request: &AnswerableRequest, detail: String) -> EvidenceAssessment {
    EvidenceAssessment {
        request: request.clone(),
        schema: SCHEMA_EVIDENCE_ASSESSMENT.into(),
        id: format!("{}.assessment", request.id),
        envelope: request.envelope.id.clone(),
        status: EvidenceStatus::Invalid,
        satisfied: Vec::new(),
        missing: Vec::new(),
        blocked: Vec::new(),
        optional_missing: Vec::new(),
        optional_blocked: Vec::new(),
        predicate_trace: vec![PredicateTrace {
            node: "declared_statistics".into(),
            result: "invalid".into(),
            detail: Some(detail),
        }],
        caveat: "谓词只能引用 envelope 自己声明的统计量；未声明的引用是声明错误，\
                 不是可回答或不可确定。"
            .into(),
        provenance: json!({
            "component": "envelope",
            "operation": "envelope.assess",
            "envelope": request.envelope.id,
            "evidence": request.evidence.id,
        }),
    }
}

/// 三值判定加「声明错误」。`Unknown` 是延迟状态并带原因，不是失败兜底。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    True,
    False,
    Unknown,
    Invalid,
}

fn evaluate(
    predicate: &Predicate,
    stats: &BTreeMap<&str, &StatisticValue>,
    usable: &BTreeSet<String>,
) -> (Verdict, Vec<PredicateTrace>) {
    let mut trace = Vec::new();
    let verdict = evaluate_node(predicate, stats, usable, &mut trace);
    (verdict, trace)
}

fn evaluate_node(
    predicate: &Predicate,
    stats: &BTreeMap<&str, &StatisticValue>,
    usable: &BTreeSet<String>,
    trace: &mut Vec<PredicateTrace>,
) -> Verdict {
    match predicate {
        Predicate::Has { statistic } => {
            let verdict = match stats.get(statistic.as_str()) {
                Some(_) if usable.contains(statistic) => Verdict::True,
                Some(_) => Verdict::Unknown,
                None => Verdict::Unknown,
            };
            let detail = match verdict {
                Verdict::True | Verdict::False => None,
                _ => Some(available_detail(statistic, stats)),
            };
            push(trace, format!("has({statistic})"), verdict, detail);
            verdict
        }
        Predicate::StatusIs { statistic, status } => {
            let verdict = match stats.get(statistic.as_str()) {
                Some(item) if &item.status == status => Verdict::True,
                Some(_) => Verdict::False,
                None => Verdict::Unknown,
            };
            let detail = match verdict {
                Verdict::Unknown => Some(format!(
                    "证据里没有统计量 `{statistic}`，无法判断它是否为状态 {status}"
                )),
                _ => None,
            };
            push(
                trace,
                format!("status_is({statistic},{status})"),
                verdict,
                detail,
            );
            verdict
        }
        Predicate::Compare {
            statistic,
            op,
            bound,
        } => {
            let item = usable
                .contains(statistic)
                .then(|| stats.get(statistic.as_str()).copied())
                .flatten();
            let Some(item) = item else {
                push(
                    trace,
                    format!("compare({statistic})"),
                    Verdict::Unknown,
                    Some("统计量缺失或未通过要求，不能用于比较".into()),
                );
                return Verdict::Unknown;
            };
            let Some(value) = item.value else {
                push(
                    trace,
                    format!("compare({statistic})"),
                    Verdict::Unknown,
                    Some("读数为空；没有值不能用于比较".into()),
                );
                return Verdict::Unknown;
            };
            if let (Some(left), Some(right)) = (item.identity.unit.as_ref(), bound.unit.as_ref()) {
                if !units_comparable(left, right) {
                    push(
                        trace,
                        format!("compare({statistic})"),
                        Verdict::Invalid,
                        Some(format!("单位不匹配：{left} vs {right}")),
                    );
                    return Verdict::Invalid;
                }
            }
            let verdict = match compare(value, *op, bound.value) {
                true => Verdict::True,
                false => Verdict::False,
            };
            push(
                trace,
                format!("compare({statistic})"),
                verdict,
                Some(format!(
                    "{value} vs {}{}",
                    bound.value,
                    bound.unit.as_deref().unwrap_or("")
                )),
            );
            verdict
        }
        Predicate::All { items } => {
            let mut unknown = false;
            for item in items {
                match evaluate_node(item, stats, usable, trace) {
                    Verdict::False => {
                        push(trace, "all".into(), Verdict::False, None);
                        return Verdict::False;
                    }
                    Verdict::Invalid => return Verdict::Invalid,
                    Verdict::Unknown => unknown = true,
                    Verdict::True => {}
                }
            }
            let verdict = if unknown {
                Verdict::Unknown
            } else {
                Verdict::True
            };
            push(trace, "all".into(), verdict, None);
            verdict
        }
        Predicate::Any { items } => {
            let mut unknown = false;
            for item in items {
                match evaluate_node(item, stats, usable, trace) {
                    Verdict::True => {
                        push(trace, "any".into(), Verdict::True, None);
                        return Verdict::True;
                    }
                    Verdict::Invalid => return Verdict::Invalid,
                    Verdict::Unknown => unknown = true,
                    Verdict::False => {}
                }
            }
            let verdict = if unknown {
                Verdict::Unknown
            } else {
                Verdict::False
            };
            push(trace, "any".into(), verdict, None);
            verdict
        }
        Predicate::Not { item } => match evaluate_node(item, stats, usable, trace) {
            Verdict::True => {
                push(trace, "not".into(), Verdict::False, None);
                Verdict::False
            }
            Verdict::False => {
                push(trace, "not".into(), Verdict::True, None);
                Verdict::True
            }
            other => other,
        },
    }
}

/// `has` 判不出「真」时，把原因写成能读出来的话：缺席与「在场但没通过要求」不是一回事。
fn available_detail(statistic: &str, stats: &BTreeMap<&str, &StatisticValue>) -> String {
    if stats.contains_key(statistic) {
        format!("统计量 `{statistic}` 在场，但没通过 envelope 为它声明的要求（身份/状态/精度/截断）")
    } else {
        format!("证据里没有统计量 `{statistic}`")
    }
}

fn compare(left: f64, op: CompareOp, right: f64) -> bool {
    match op {
        CompareOp::Gt => left > right,
        CompareOp::Ge => left >= right,
        CompareOp::Lt => left < right,
        CompareOp::Le => left <= right,
        CompareOp::Eq => left == right,
        CompareOp::Ne => left != right,
    }
}

fn push(trace: &mut Vec<PredicateTrace>, node: String, verdict: Verdict, detail: Option<String>) {
    let result = match verdict {
        Verdict::True => "true",
        Verdict::False => "false",
        Verdict::Unknown => "unknown",
        Verdict::Invalid => "invalid",
    };
    trace.push(PredicateTrace {
        node,
        result: result.into(),
        detail,
    });
}
