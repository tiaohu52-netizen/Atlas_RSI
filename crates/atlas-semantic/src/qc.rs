//! Quality-control arithmetic for the semantic projection.
//!
//! These functions only derive and compare declared evidence. They never invent
//! a mass, support count, residual, or pass/fail state: a missing input stays
//! missing (`None` / an explicit repair), and a threshold that was not declared
//! means "not judged", not "passed".

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use crate::{
    Diagnostic, FamilyEvidence, Repair, SemanticEvaluationInput, SemanticMissing,
    SemanticObservation, SemanticStatus,
};

/// 七个质量维度；每个维度独立给出状态，互不替代。
pub(crate) fn diagnostics(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
    mean_contrast: &BTreeMap<String, f64>,
    coverage: f64,
    entropy: f64,
    sufficient_coverage: Option<bool>,
) -> Vec<Diagnostic> {
    vec![
        expected_behavior(observation, input),
        replay_deviation(observation, input),
        counterfactual_effect(observation, input),
        structure_share(
            observation,
            input,
            mean_contrast,
            coverage,
            entropy,
            sufficient_coverage,
        ),
        realization_confidence(observation, input),
        training_change(observation, input),
        realization_direction(observation, input),
    ]
}

fn expected_behavior(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "expected_behavior";
    let Some(expectation) = &input.expectation else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "expectation",
            "expectation",
            "declare a versioned vocabulary expectation",
        );
    };
    let left = expectation
        .left
        .as_deref()
        .and_then(|name| score(observation, name));
    let right = expectation
        .right
        .as_deref()
        .and_then(|name| score(observation, name));
    // 缺一侧候选时不能把缺的分数当 0：0 是一个测量值，缺失不是。
    let signed = match (left, right) {
        (Some(left), Some(right)) => Some(directed_score(left - right, &observation.direction)),
        _ => None,
    };
    let tolerance = input.thresholds.score_tolerance;
    let (value, passed) = match expectation.relation.as_str() {
        "present" | "positive" => {
            let Some(left) = left else {
                return missing_diag(
                    key,
                    SemanticStatus::Error,
                    "expectation.left",
                    "expectation.left",
                    "`present` requires a left candidate",
                );
            };
            (
                directed_score(left, &observation.direction),
                directed_score(left, &observation.direction) > tolerance,
            )
        }
        "ordered" | "left_gt_right" | "contrast_positive" => {
            let Some(signed) = signed else {
                return missing_diag(
                    key,
                    SemanticStatus::Missing,
                    "expectation.left/right",
                    "expectation.left",
                    "an ordering verdict needs both measured candidates; missing is not zero",
                );
            };
            (signed, signed > tolerance)
        }
        "right_gt_left" | "contrast_negative" => {
            let Some(signed) = signed else {
                return missing_diag(
                    key,
                    SemanticStatus::Missing,
                    "expectation.left/right",
                    "expectation.left",
                    "an ordering verdict needs both measured candidates; missing is not zero",
                );
            };
            (signed, signed < -tolerance)
        }
        "left_eq_right" | "contrast_zero" => {
            let Some(signed) = signed else {
                return missing_diag(
                    key,
                    SemanticStatus::Missing,
                    "expectation.left/right",
                    "expectation.left",
                    "an equality verdict needs both measured candidates; missing is not zero",
                );
            };
            (signed.abs(), signed.abs() <= tolerance)
        }
        _ => {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "expectation.relation",
                "expectation.relation",
                "declare a supported relation and required candidate(s)",
            );
        }
    };
    diag(
        key,
        Some(value),
        json!({"passed": passed, "relation": expectation.relation, "source": expectation.source}),
    )
}

fn replay_deviation(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "replay_deviation";
    let Some(replay) = &input.replay else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "replay",
            "replay",
            "supply an independently measured identity-matched replay",
        );
    };
    let mut deviations = Vec::new();
    for (name, replay_score) in &replay.scores {
        let Some(current) = score(observation, name) else {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "replay.scores",
                "replay.scores",
                "replay candidate is missing",
            );
        };
        deviations.push((current - replay_score).abs());
    }
    for (contrast, replay_difference) in &replay.differences {
        let Some((left, right)) = contrast.split_once('|') else {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "replay.differences",
                "replay.differences",
                "difference keys must be `left|right`",
            );
        };
        let (Some(left), Some(right)) = (score(observation, left), score(observation, right))
        else {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "replay.differences",
                "replay.differences",
                "replay contrast candidates are missing",
            );
        };
        deviations.push(((left - right) - replay_difference).abs());
    }
    if deviations.is_empty() {
        // 空 replay 不是「零偏差」：没有可比对的分数时 0/0 会同时伪造
        // `max=0`、`rms=NaN` 和一个 passed=true。
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "replay",
            "replay",
            "supply at least one replay score or difference; an empty replay is not a zero deviation",
        );
    }
    let max = deviations.iter().copied().fold(0.0, f64::max);
    let rms = (deviations.iter().map(|value| value * value).sum::<f64>() / deviations.len() as f64)
        .sqrt();
    let tolerance = replay.tolerance.max(input.thresholds.score_tolerance);
    diag(
        key,
        Some(max),
        json!({"rms": rms, "tolerance": tolerance, "passed": max <= tolerance, "source": replay.source}),
    )
}

fn counterfactual_effect(
    _observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "counterfactual_effect";
    let Some(counterfactual) = &input.counterfactual else {
        return missing_diag(
            key,
            SemanticStatus::NeedsBackend,
            "counterfactual",
            "counterfactual",
            "supply measured before/after execution; no effect is inferred locally",
        );
    };
    if !counterfactual.execution_validated {
        return missing_diag(
            key,
            SemanticStatus::NeedsBackend,
            "counterfactual.execution_validated",
            "counterfactual",
            "externally validate execution identity and response completeness",
        );
    }
    let mut signed = Vec::new();
    for (name, after) in &counterfactual.intervention {
        let Some(before) = counterfactual.baseline.get(name) else {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "counterfactual.baseline",
                "counterfactual",
                "every intervention score needs a baseline",
            );
        };
        signed.push(json!({"candidate": name, "delta": after - before}));
    }
    for (contrast, effect) in &counterfactual.differences {
        signed.push(json!({"contrast": contrast, "delta": effect}));
    }
    if signed.is_empty() {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "counterfactual",
            "counterfactual",
            "supply measured before/after scores or contrasts; an empty counterfactual is not a zero effect",
        );
    }
    let max_abs = signed
        .iter()
        .filter_map(|effect| effect["delta"].as_f64())
        .fold(0.0_f64, |maximum, effect| maximum.max(effect.abs()));
    diag(
        key,
        Some(max_abs),
        json!({"effects": signed, "source": counterfactual.source, "measured": true, "causal_claim": false}),
    )
}

fn structure_share(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
    mean_contrast: &BTreeMap<String, f64>,
    coverage: f64,
    entropy: f64,
    sufficient_coverage: Option<bool>,
) -> Diagnostic {
    let mut data = json!({
        "mean_contrast": mean_contrast,
        "candidate_coverage": coverage,
        "candidate_entropy": entropy,
        "support_n": observation.support_n,
        "sufficient_coverage": sufficient_coverage,
    });
    let mut gaps = Vec::new();
    if let Some(residual) = input.residual_mass {
        data["residual_mass"] = json!(residual);
        if (coverage + residual - 1.0).abs() > input.thresholds.tolerance {
            data["mass_balance_consistent"] = json!(false);
            gaps.push(missing(
                "mass_balance",
                "residual_mass",
                "candidate mass plus residual mass must sum to one within tolerance",
            ));
        } else {
            data["mass_balance_consistent"] = json!(true);
        }
    } else {
        gaps.push(missing(
            "residual_mass",
            "residual_mass",
            "measure full-vocabulary residual mass; do not infer it as zero",
        ));
    }
    Diagnostic {
        key: "structure_share".to_string(),
        status: if gaps.is_empty() {
            SemanticStatus::Ok
        } else {
            SemanticStatus::Partial
        },
        value: Some(coverage),
        data: data.as_object().cloned().unwrap_or_default(),
        missing: gaps,
    }
}

fn realization_confidence(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "realization_confidence";
    let Some(_replay) = &input.replay else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "replay",
            "replay",
            "confidence requires replay deviation and an explicit external confidence mapping",
        );
    };
    if observation
        .alignment
        .values()
        .any(|id| id.trim().is_empty())
    {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "observation.alignment",
            "observation.alignment",
            "candidate alignment is invalid",
        );
    }
    let Some(mapping) = input.meta.get("confidence_mapping") else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "meta.confidence_mapping",
            "meta.confidence_mapping",
            "declare the external deviation-to-confidence mapping; no task accuracy is implied",
        );
    };
    if mapping.get("kind").and_then(Value::as_str) != Some("exp_negative_max_deviation") {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "meta.confidence_mapping.kind",
            "meta.confidence_mapping",
            "P0 supports only the declared `exp_negative_max_deviation` mapping",
        );
    }
    let Some(scale) = mapping.get("scale").and_then(Value::as_f64) else {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "meta.confidence_mapping.scale",
            "meta.confidence_mapping",
            "mapping scale must be finite and positive",
        );
    };
    if !scale.is_finite() || scale <= 0.0 {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "meta.confidence_mapping.scale",
            "meta.confidence_mapping",
            "mapping scale must be finite and positive",
        );
    }
    let replay_diagnostic = replay_deviation(observation, input);
    let Some(max_deviation) = replay_diagnostic.value else {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "replay",
            "replay",
            "replay deviation is unavailable",
        );
    };
    let confidence = (-max_deviation / scale).exp();
    diag(
        key,
        Some(confidence),
        json!({"max_replay_deviation": max_deviation, "scale": scale, "mapping": "exp_negative_max_deviation", "task_accuracy": false}),
    )
}

fn training_change(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "training_change";
    let Some(baseline) = &input.baseline else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "baseline",
            "baseline",
            "supply an identity-matched pre-change observation",
        );
    };
    if !input.alignment_assessed {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "alignment_assessed",
            "alignment_assessed",
            "cross-checkpoint shared-vocabulary alignment must be assessed, not assumed from names",
        );
    }
    let mut changes = BTreeMap::new();
    let mut maximum: f64 = 0.0;
    for current in &observation.candidates {
        let name = &current.name;
        let Some(previous) = baseline.scores.get(name) else {
            return missing_diag(
                key,
                SemanticStatus::Missing,
                format!("baseline.scores.{name}"),
                "baseline.scores",
                "every current candidate needs a historical score for a complete training-change profile",
            );
        };
        let delta = current.score - previous;
        maximum = maximum.max(delta.abs());
        changes.insert(name.clone(), delta);
    }
    if changes.is_empty() {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "baseline.scores",
            "baseline.scores",
            "no candidates to compare; an empty comparison is not a zero change",
        );
    }
    diag(
        key,
        Some(maximum),
        json!({"changes": changes, "source": baseline.source, "identity_matched": true, "alignment_assessed": true}),
    )
}

fn realization_direction(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Diagnostic {
    let key = "realization_direction";
    let Some(expectation) = &input.expectation else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "expectation",
            "expectation",
            "direction requires an independently declared candidate contrast",
        );
    };
    let Some((left_name, right_name)) = expectation
        .left
        .as_deref()
        .zip(expectation.right.as_deref())
    else {
        return missing_diag(
            key,
            SemanticStatus::Missing,
            "expectation.left/right",
            "expectation",
            "direction requires two candidates",
        );
    };
    let (Some(left), Some(right)) = (
        score(observation, left_name),
        score(observation, right_name),
    ) else {
        return missing_diag(
            key,
            SemanticStatus::Error,
            "expectation.left/right",
            "expectation",
            "direction candidates are missing",
        );
    };
    let delta = directed_score(left - right, &observation.direction);
    let tolerance = input.thresholds.score_tolerance;
    let actual_sign = if delta > tolerance {
        1
    } else if delta < -tolerance {
        -1
    } else {
        0
    };
    let expected_sign = match expectation.relation.as_str() {
        "ordered" | "left_gt_right" | "contrast_positive" => 1,
        "right_gt_left" | "contrast_negative" => -1,
        "left_eq_right" | "contrast_zero" => 0,
        _ => {
            return missing_diag(
                key,
                SemanticStatus::Error,
                "expectation.relation",
                "expectation.relation",
                "direction relation is not declared",
            );
        }
    };
    let mut data = json!({"left": left_name, "right": right_name, "expected_sign": expected_sign, "actual_sign": actual_sign, "passed": actual_sign == expected_sign});
    if let Some(replay) = &input.replay {
        if let Some(replay_delta) = replay.differences.get(&format!("{left_name}|{right_name}")) {
            let replay_delta = directed_score(*replay_delta, &observation.direction);
            let replay_sign = if replay_delta > tolerance {
                1
            } else if replay_delta < -tolerance {
                -1
            } else {
                0
            };
            data["replay_sign"] = json!(replay_sign);
            data["replay_direction_preserved"] = json!(actual_sign == replay_sign);
        }
    }
    diag(key, Some(delta), data)
}

/// 声明质量 → （覆盖率, 归一化质量）。
///
/// 份额是**声明过的**词表质量：部分候选缺 mass 时不能把缺的那个当 0
/// （0 是一个测量值，缺声明不是），全部缺失时覆盖率和熵都推不出来。
pub(crate) fn candidate_mass(
    observation: &SemanticObservation,
) -> Result<(f64, BTreeMap<String, f64>), Vec<Repair>> {
    if observation.mass_kind != "exclusive_full_vocabulary" {
        return Err(vec![repair(
            "mass_kind",
            "mass_kind",
            "P0 mass arithmetic requires `exclusive_full_vocabulary`; add a reviewed estimator for other open vocabularies",
        )]);
    }
    let declared = observation
        .candidates
        .iter()
        .filter(|candidate| candidate.probability_mass.is_some())
        .count();
    if declared == 0 {
        return Err(vec![repair(
            "candidate_mass_missing",
            "candidates.probability_mass",
            "no candidate declares probability_mass; coverage and entropy cannot be derived (declare masses, or drop mass-based QC)",
        )]);
    }
    if declared != observation.candidates.len() {
        return Err(vec![repair(
            "candidate_mass_partial",
            "candidates.probability_mass",
            format!(
                "only {declared}/{} candidates declare probability_mass; declare it for every candidate or for none",
                observation.candidates.len()
            ),
        )]);
    }
    let total = observation
        .candidates
        .iter()
        .filter_map(|candidate| candidate.probability_mass)
        .sum::<f64>();
    if !total.is_finite() || total <= 0.0 || total > 1.0 + 1e-9 {
        return Err(vec![repair(
            "candidate_mass",
            "candidates.probability_mass",
            "declared full-vocabulary candidate mass must be finite, positive, and at most one",
        )]);
    }
    let normalized = observation
        .candidates
        .iter()
        .map(|candidate| {
            let mass = candidate
                .probability_mass
                .expect("全部候选都已声明 mass（上面已检查）");
            (candidate.name.clone(), mass / total)
        })
        .collect();
    Ok((total, normalized))
}

/// 归一化候选熵：Shannon 熵除以 `ln(candidate_count)`，落在 `[0, 1]`。
pub(crate) fn normalized_entropy(mass: &BTreeMap<String, f64>) -> f64 {
    if mass.len() <= 1 {
        return 0.0;
    }
    let entropy = -mass
        .values()
        .filter(|mass| **mass > 0.0)
        .map(|mass| mass * mass.ln())
        .sum::<f64>();
    (entropy / (mass.len() as f64).ln()).clamp(0.0, 1.0)
}

/// 覆盖充分性：没门限 → 不裁定；门限在但证据缺 → 不裁定；否则按声明门限判定。
pub(crate) fn coverage_sufficiency(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
    coverage: f64,
    entropy: f64,
) -> Option<bool> {
    let thresholds = &input.thresholds;
    if [
        thresholds.support_cut.is_some(),
        thresholds.required_family_coverage.is_some(),
        thresholds.coverage_min.is_some(),
        thresholds.entropy_max.is_some(),
        thresholds.residual_max.is_some(),
    ]
    .iter()
    .all(|requested| !requested)
    {
        return None;
    }
    if let Some(required) = thresholds.required_family_coverage {
        let Some(family) = &input.family else {
            return None;
        };
        if family_coverage(family).map_or(true, |actual| actual < required) {
            return Some(false);
        }
    }
    if let Some(maximum) = thresholds.residual_max {
        let residual = input.residual_mass?;
        if residual > maximum {
            return Some(false);
        }
    }
    Some(
        thresholds
            .support_cut
            .map_or(true, |minimum| observation.support_n >= minimum)
            && thresholds
                .coverage_min
                .map_or(true, |minimum| coverage >= minimum)
            && thresholds
                .entropy_max
                .map_or(true, |maximum| entropy <= maximum),
    )
}

fn family_coverage(family: &FamilyEvidence) -> Option<f64> {
    if family.member_ids.is_empty() {
        return None;
    }
    let members: BTreeSet<_> = family.member_ids.iter().collect();
    let observed: BTreeSet<_> = family.observed_ids.iter().collect();
    if members.len() != family.member_ids.len()
        || observed.len() != family.observed_ids.len()
        || !observed.is_subset(&members)
    {
        return None;
    }
    Some(observed.len() as f64 / members.len() as f64)
}

/// 聚合状态：Error > NeedsBackend > Partial > 全 Missing > Ok。
pub(crate) fn diagnostics_status(diagnostics: &[Diagnostic]) -> SemanticStatus {
    if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::Error)
    {
        SemanticStatus::Error
    } else if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::NeedsBackend)
    {
        SemanticStatus::NeedsBackend
    } else if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::Partial)
    {
        SemanticStatus::Partial
    } else if diagnostics
        .iter()
        .all(|diagnostic| diagnostic.status == SemanticStatus::Missing)
    {
        SemanticStatus::Missing
    } else {
        SemanticStatus::Ok
    }
}

fn score(observation: &SemanticObservation, name: &str) -> Option<f64> {
    observation
        .candidates
        .iter()
        .find(|candidate| candidate.name == name)
        .map(|candidate| candidate.score)
}

/// 方向已由输入闸限定为 `higher` / `lower`；这里不再为其它字符串发明语义。
pub(crate) fn directed_score(value: f64, direction: &str) -> f64 {
    if direction == "lower" {
        -value
    } else {
        value
    }
}

fn missing_diag(
    key: &str,
    status: SemanticStatus,
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> Diagnostic {
    Diagnostic {
        key: key.to_string(),
        status,
        value: None,
        data: Map::new(),
        missing: vec![missing(code, path, unlock)],
    }
}

fn missing(
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> SemanticMissing {
    SemanticMissing {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}

fn diag(key: &str, value: Option<f64>, data: Value) -> Diagnostic {
    Diagnostic {
        key: key.to_string(),
        status: SemanticStatus::Ok,
        value,
        data: data.as_object().cloned().unwrap_or_default(),
        missing: Vec::new(),
    }
}

pub(crate) fn repair(
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> Repair {
    Repair {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}
