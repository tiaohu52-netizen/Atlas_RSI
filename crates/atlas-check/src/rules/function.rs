//! Consistency rules for response-profile function candidates.

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_FUNCTION_CANDIDATES: &str = "process.function_candidates_consistent";
pub(crate) const TH_FUNCTION_CANDIDATES: &str =
    "status ∈ {ok,partial,undetermined,needs_backend,error} 且非 ok 必须有 >=1 条 reason；ok 必须有 >=1 个候选；每个候选 unit_ids 数量 >=1、id 非空、status ∈ {open,narrowed,contradicted}";
pub(crate) const FIX_FUNCTION_CANDIDATES: &str =
    "补 unit_results/grouping，或把状态降为 partial/undetermined；不要把相似升级为同一功能";

pub(crate) const ID_FUNCTION_CANDIDATE: &str = "process.function_candidate_consistent";
pub(crate) const TH_FUNCTION_CANDIDATE: &str =
    "unit_ids 数量 >=1；status ∈ {open,narrowed,contradicted}；narrowed 必须有 failure_domain 或 >=1 条 unexplained；contradicted 必须有 failure_domain";
pub(crate) const FIX_FUNCTION_CANDIDATE: &str =
    "补响应轮廓或反例；label 只是标注，不能当身份";

fn parse<T: serde::de::DeserializeOwned>(
    value: &Value,
    id: &str,
    threshold: &str,
    fix: &str,
    label: &str,
) -> Result<T, Vec<Violation>> {
    serde_json::from_value(value.clone()).map_err(|error| {
        vec![violation(
            id,
            threshold,
            fix,
            &format!("无法按 {label} 解析：{error}"),
        )]
    })
}

fn candidate_errors(candidate: &atlas_process::FunctionCandidate) -> Vec<String> {
    let mut errors = Vec::new();
    if candidate.schema != atlas_process::SCHEMA_FUNCTION_CANDIDATE {
        errors.push(format!(
            "schema 必须是 {}，实际是 {}",
            atlas_process::SCHEMA_FUNCTION_CANDIDATE,
            candidate.schema
        ));
    }
    if candidate.id.trim().is_empty() {
        errors.push("候选 id 为空".into());
    }
    if candidate.response_profile.unit_ids.is_empty() {
        errors.push("response_profile.unit_ids 为空".into());
    }
    if !matches!(
        candidate.status.as_str(),
        "open" | "narrowed" | "contradicted"
    ) {
        errors.push(format!("未知候选 status `{}`", candidate.status));
    }
    if candidate.status == "narrowed"
        && candidate.failure_domain.is_none()
        && candidate.unexplained.is_empty()
    {
        errors.push("narrowed 必须有 failure_domain 或 unexplained".into());
    }
    if candidate.status == "contradicted" && candidate.failure_domain.is_none() {
        errors.push("contradicted 必须有 failure_domain".into());
    }
    errors
}

pub(crate) fn check_function_candidates(value: &Value) -> Vec<Violation> {
    let result: atlas_process::FunctionCandidatesResult = match parse(
        value,
        ID_FUNCTION_CANDIDATES,
        TH_FUNCTION_CANDIDATES,
        FIX_FUNCTION_CANDIDATES,
        "atlas.function_candidates_result/1",
    ) {
        Ok(result) => result,
        Err(error) => return error,
    };
    let push = |message: String| {
        violation(
            ID_FUNCTION_CANDIDATES,
            TH_FUNCTION_CANDIDATES,
            FIX_FUNCTION_CANDIDATES,
            &message,
        )
    };
    let mut violations = Vec::new();
    if !matches!(
        result.status.as_str(),
        "ok" | "partial" | "undetermined" | "needs_backend" | "error"
    ) {
        violations.push(push(format!("未知 status `{}`", result.status)));
    }
    if result.status == "ok" && result.candidates.is_empty() {
        violations.push(push("ok 但没有任何候选".into()));
    }
    if result.status != "ok"
        && result.reason.as_deref().unwrap_or("").trim().is_empty()
    {
        violations.push(push("非 ok 必须给 reason".into()));
    }
    for candidate in &result.candidates {
        for error in candidate_errors(candidate) {
            violations.push(push(format!("候选 `{}`: {error}", candidate.id)));
        }
    }
    violations
}

pub(crate) fn check_function_candidate(value: &Value) -> Vec<Violation> {
    let candidate: atlas_process::FunctionCandidate = match parse(
        value,
        ID_FUNCTION_CANDIDATE,
        TH_FUNCTION_CANDIDATE,
        FIX_FUNCTION_CANDIDATE,
        "atlas.function_candidate/1",
    ) {
        Ok(candidate) => candidate,
        Err(error) => return error,
    };
    candidate_errors(&candidate)
        .into_iter()
        .map(|error| {
            violation(
                ID_FUNCTION_CANDIDATE,
                TH_FUNCTION_CANDIDATE,
                FIX_FUNCTION_CANDIDATE,
                &error,
            )
        })
        .collect()
}
