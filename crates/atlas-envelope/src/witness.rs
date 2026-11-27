//! Executable witnesses for undetermined answers.
//!
//! Candidates are Atlas formula sources (data) evaluated by `atlas-formula`.
//! A verified witness proves that two admissible candidates in the declared
//! class disagree at the target. Failure to find one is **not** a proof of
//! identifiability, and the artifact says so.

use crate::contract::*;
use crate::schema::{SCHEMA_EXECUTABLE_WITNESS, SCHEMA_WITNESS_REQUEST};
use atlas_formula::{Library, Value};
use serde_json::json;
use std::collections::BTreeSet;

/// Search one declared hypothesis class for a two-candidate disagreement.
pub fn search(request: &WitnessRequest) -> Result<ExecutableWitness, String> {
    if request.schema != SCHEMA_WITNESS_REQUEST {
        return Err(format!(
            "request schema 应为 {SCHEMA_WITNESS_REQUEST}，得到 {}",
            request.schema
        ));
    }
    if request.hypothesis.candidates.is_empty() {
        return Err("hypothesis.candidates 不能为空".into());
    }
    if request.observations.is_empty() {
        return Err("witness 需要至少一条观测约束".into());
    }
    if !request.mismatch_tolerance.is_finite()
        || request.mismatch_tolerance < 0.0
        || !request.target.input.is_finite()
        || request.observations.iter().any(|observation| {
            !observation.input.is_finite()
                || !observation.expected.is_finite()
                || !observation.tolerance.is_finite()
                || observation.tolerance < 0.0
        })
    {
        return Err(
            "witness 的 input/expected/tolerance 必须是有限值，且 tolerance 不能为负".into(),
        );
    }
    let mut candidate_ids = BTreeSet::new();
    let mut formula_names = BTreeSet::new();
    for candidate in &request.hypothesis.candidates {
        if !candidate_ids.insert(candidate.id.as_str()) {
            return Err(format!("candidate id 重复：{}", candidate.id));
        }
        if !formula_names.insert(candidate.name.as_str()) {
            return Err(format!("candidate formula name 重复：{}", candidate.name));
        }
    }
    let sources: Vec<&str> = request
        .hypothesis
        .candidates
        .iter()
        .map(|candidate| candidate.formula.as_str())
        .collect();
    let library = match Library::from_sources(&sources) {
        Ok(library) => library,
        Err(error) => {
            return Ok(invalid(request, format!("公式类编译失败：{error}")));
        }
    };
    let mut admissible = Vec::new();
    let mut rejected = Vec::new();
    let mut target_values = Vec::new();
    for candidate in &request.hypothesis.candidates {
        match evaluate_candidate(&library, candidate, request) {
            Ok(value) => {
                admissible.push(candidate.id.clone());
                target_values.push((candidate.id.clone(), value));
            }
            Err(reason) => rejected.push(CandidateRejection {
                id: candidate.id.clone(),
                reason,
            }),
        }
    }
    if admissible.len() < 2 {
        return Ok(ExecutableWitness {
            request: request.clone(),
            schema: SCHEMA_EXECUTABLE_WITNESS.into(),
            id: format!("{}.witness", request.id),
            status: WitnessStatus::NoWitness,
            admissible,
            rejected,
            disagreement: None,
            constraints_checked: request
                .observations
                .iter()
                .map(|observation| observation.id.clone())
                .collect(),
            caveat: "在声明的候选类内没有找到第二个可采纳候选；这不是可识别性证明，\
                     只是“该类别内未找到见证”。"
                .into(),
            provenance: provenance(request),
        });
    }
    for left in 0..target_values.len() {
        for right in (left + 1)..target_values.len() {
            let (left_id, left_value) = &target_values[left];
            let (right_id, right_value) = &target_values[right];
            let delta = (left_value - right_value).abs();
            if delta > request.mismatch_tolerance {
                return Ok(ExecutableWitness {
                    request: request.clone(),
                    schema: SCHEMA_EXECUTABLE_WITNESS.into(),
                    id: format!("{}.witness", request.id),
                    status: WitnessStatus::Verified,
                    admissible,
                    rejected,
                    disagreement: Some(Disagreement {
                        left: left_id.clone(),
                        right: right_id.clone(),
                        at: request.target.input,
                        left_value: *left_value,
                        right_value: *right_value,
                        delta,
                    }),
                    constraints_checked: request
                        .observations
                        .iter()
                        .map(|observation| observation.id.clone())
                        .collect(),
                    caveat: "见证只在声明的候选类与观测容差内成立；它证明现有证据不足以\
                             区分这两个候选，不证明真实模型属于其中任何一个。"
                        .into(),
                    provenance: provenance(request),
                });
            }
        }
    }
    Ok(ExecutableWitness {
        request: request.clone(),
        schema: SCHEMA_EXECUTABLE_WITNESS.into(),
        id: format!("{}.witness", request.id),
        status: WitnessStatus::NoWitness,
        admissible,
        rejected,
        disagreement: None,
        constraints_checked: request
            .observations
            .iter()
            .map(|observation| observation.id.clone())
            .collect(),
        caveat: "可采纳候选在目标点没有超过声明容差的分歧；这是“未找到见证”，\
                 不是可识别性证明。"
            .into(),
        provenance: provenance(request),
    })
}

/// 候选类自身不成立时的产物：`invalid`，且不产出任何读数。
fn invalid(request: &WitnessRequest, reason: String) -> ExecutableWitness {
    ExecutableWitness {
        request: request.clone(),
        schema: SCHEMA_EXECUTABLE_WITNESS.into(),
        id: format!("{}.witness", request.id),
        status: WitnessStatus::Invalid,
        admissible: Vec::new(),
        rejected: vec![CandidateRejection {
            id: request.hypothesis.id.clone(),
            reason,
        }],
        disagreement: None,
        constraints_checked: Vec::new(),
        caveat: "候选类本身无法编译；没有产生任何见证。".into(),
        provenance: provenance(request),
    }
}

/// 用 `atlas-formula` 的通用求值器跑一个候选：先过全部观测约束，再取目标点读数。
///
/// 这里没有任何按函数形状写死的算术分支——公式是数据，编译器与求值器都在
/// `atlas-formula` 里。返回数组的候选不是标量函数，按不成立处理。
fn evaluate_candidate(
    library: &Library,
    candidate: &WitnessCandidate,
    request: &WitnessRequest,
) -> Result<f64, String> {
    let check = |input: f64| -> Result<f64, String> {
        match library.eval(&candidate.name, &[Value::Scalar(input)]) {
            None => Err(format!("公式 `{}` 不在编译后的库里", candidate.name)),
            Some(Err(error)) => Err(format!("公式 `{}` 求值失败：{error}", candidate.name)),
            Some(Ok(Value::Scalar(value))) => Ok(value),
            Some(Ok(Value::Vector(_) | Value::Matrix { .. } | Value::Tensor(_))) => {
                Err(format!("公式 `{}` 返回数组；见证候选必须是标量函数", candidate.name))
            }
        }
    };
    for observation in &request.observations {
        let value = check(observation.input)?;
        if (value - observation.expected).abs() > observation.tolerance {
            return Err(format!(
                "观测 `{}` 不满足：预测 {}，期望 {}，容差 {}",
                observation.id, value, observation.expected, observation.tolerance
            ));
        }
    }
    check(request.target.input)
}

/// 判定消费了哪些声明。
fn provenance(request: &WitnessRequest) -> serde_json::Value {
    json!({
        "component": "envelope",
        "operation": "envelope.witness",
        "hypothesis": request.hypothesis.id,
        "target": request.target,
        "mismatch_tolerance": request.mismatch_tolerance,
        "assumptions": request.hypothesis.assumptions,
    })
}
