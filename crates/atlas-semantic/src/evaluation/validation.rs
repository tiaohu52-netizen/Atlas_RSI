//! 输入闸：在派生任何数值之前逐条拒绝不合契约的证据。
//!
//! 这里只检查「声明是否自洽、身份是否齐全、词表引用是否存在」，
//! 不计算任何质量分数；数值判定在 [`crate::qc`] 与 [`crate::project`] 里做。

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    CandidateContrast, FamilyEvidence, Repair, SemanticEvaluationInput, SemanticIdentity,
    SemanticObservation, SemanticProvenance, SemanticRun,
};

/// 校验 run 级与 observation 级的输入契约。
///
/// 只检查声明自洽、身份齐全与词表引用存在，不计算质量分数。
pub fn semantic_violations(run: &SemanticRun) -> Vec<Repair> {
    let mut out = Vec::new();
    text(&run.run_id, "run_id", &mut out);
    if run.schema != crate::SCHEMA_SEMANTIC_RUN {
        out.push(repair(
            "schema",
            "schema",
            format!("use `{}`", crate::SCHEMA_SEMANTIC_RUN),
        ));
    }
    provenance(&run.projection, "projection", &mut out);
    if run.observations.is_empty() {
        out.push(repair(
            "observations",
            "observations",
            "supply at least one candidate observation",
        ));
    }
    let mut observation_ids = BTreeSet::new();
    for (index, observation) in run.observations.iter().enumerate() {
        let path = format!("observations[{index}]");
        if !observation_ids.insert(&observation.id) {
            out.push(repair(
                "duplicate_observation",
                format!("{path}.id"),
                "use a unique external observation id",
            ));
        }
        for (name, value) in [
            ("id", &observation.id),
            ("intermediate_level", &observation.intermediate_level),
            ("intermediate_id", &observation.intermediate_id),
            ("unit", &observation.unit),
            ("estimator", &observation.estimator),
            ("direction", &observation.direction),
            ("mass_kind", &observation.mass_kind),
            ("basis", &observation.basis),
            ("target_kind", &observation.target_kind),
        ] {
            text(value, &format!("{path}.{name}"), &mut out);
        }
        if observation.pathway.is_empty() || observation.variable.is_empty() {
            out.push(repair(
                "identity",
                path.clone(),
                "declare nonempty pathway and variable selectors",
            ));
        }
        for (facet, map) in [
            ("pathway", &observation.pathway),
            ("variable", &observation.variable),
        ] {
            for (name, value) in map {
                if facet.trim().is_empty() || value.trim().is_empty() {
                    out.push(repair(
                        "identity",
                        format!("{path}.{facet}.{name}"),
                        "identity facets and values must be nonempty",
                    ));
                }
            }
        }
        if !["higher", "lower"].contains(&observation.direction.as_str()) {
            out.push(repair(
                "direction",
                format!("{path}.direction"),
                "declare common score direction as `higher` or `lower`",
            ));
        }
        if observation.support_n == 0 {
            out.push(repair(
                "support_n",
                format!("{path}.support_n"),
                "supply a positive external support count",
            ));
        }
        if observation.sample_refs.len() as u64 > observation.support_n {
            out.push(repair(
                "sample_refs",
                format!("{path}.sample_refs"),
                "retained sample references cannot exceed support_n",
            ));
        }
        provenance(
            &observation.provenance,
            &format!("{path}.provenance"),
            &mut out,
        );
        for field in [
            "recorder",
            "model",
            "context",
            "projection",
            "execution_id",
            "vocabulary",
        ] {
            let own = match field {
                "recorder" => &observation.provenance.recorder,
                "model" => &observation.provenance.model,
                "context" => &observation.provenance.context,
                "projection" => &observation.provenance.projection,
                "execution_id" => &observation.provenance.execution_id,
                _ => &observation.provenance.vocabulary,
            };
            let declared = match field {
                "recorder" => &run.projection.recorder,
                "model" => &run.projection.model,
                "context" => &run.projection.context,
                "projection" => &run.projection.projection,
                "execution_id" => &run.projection.execution_id,
                _ => &run.projection.vocabulary,
            };
            if own != declared {
                out.push(repair(
                    "provenance_mismatch",
                    format!("{path}.provenance.{field}"),
                    "observation provenance must echo its run projection declaration",
                ));
            }
        }
        if observation.candidates.is_empty() {
            out.push(repair(
                "candidates",
                format!("{path}.candidates"),
                "supply shared-vocabulary candidates",
            ));
        }
        let mut names = BTreeSet::new();
        let mut has_mass = false;
        let mut exclusive_mass = 0.0;
        for (candidate_index, candidate) in observation.candidates.iter().enumerate() {
            let at = format!("{path}.candidates[{candidate_index}]");
            text(&candidate.name, &format!("{at}.name"), &mut out);
            if !names.insert(candidate.name.as_str()) {
                out.push(repair(
                    "duplicate_candidate",
                    format!("{at}.name"),
                    "candidate names must be unique within one observation",
                ));
            }
            if let Some(semantic_id) = observation.alignment.get(&candidate.name) {
                text(
                    semantic_id,
                    &format!("{path}.alignment.{}", candidate.name),
                    &mut out,
                );
            } else {
                out.push(repair("alignment", format!("{path}.alignment.{}", candidate.name), "map every candidate to a shared-vocabulary semantic id; equal names are not alignment"));
            }
            finite(candidate.score, &format!("{at}.score"), &mut out);
            if let Some(mass) = candidate.probability_mass {
                has_mass = true;
                if !mass.is_finite() || !(0.0..=1.0).contains(&mass) {
                    out.push(repair(
                        "probability_mass",
                        format!("{at}.probability_mass"),
                        "declared mass must be finite and in [0, 1]",
                    ));
                }
                exclusive_mass += mass;
            } else if observation.mass_kind == "exclusive_full_vocabulary" {
                out.push(repair("probability_mass", format!("{at}.probability_mass"), "exclusive full-vocabulary projection requires declared candidate mass; residual is measured separately"));
            }
            let mut references = BTreeSet::new();
            for reference in &candidate.support_refs {
                text(reference, &format!("{at}.support_refs"), &mut out);
                if !references.insert(reference.as_str()) {
                    out.push(repair(
                        "duplicate_support_ref",
                        format!("{at}.support_refs"),
                        "one candidate must not cite the same sample twice",
                    ));
                }
                if !observation.sample_refs.contains(reference) {
                    out.push(repair(
                        "unknown_support_ref",
                        format!("{at}.support_refs"),
                        "candidate support references must occur in observation.sample_refs",
                    ));
                }
            }
        }
        if observation.mass_kind == "exclusive_full_vocabulary"
            && (!has_mass || exclusive_mass > 1.0 + 1e-9)
        {
            out.push(repair(
                "probability_mass_total",
                format!("{path}.candidates"),
                "exclusive full-vocabulary candidate mass must be declared and at most one",
            ));
        }
        if observation.target_kind != "shared_human_label" {
            out.push(repair(
                "target_kind",
                format!("{path}.target_kind"),
                "P0 accepts only `shared_human_label`; hidden-state identity needs different evidence",
            ));
        }
        for (contrast_index, contrast) in observation.contrasts.iter().enumerate() {
            let at = format!("{path}.contrasts[{contrast_index}]");
            contrast_violations(contrast, &at, &names, &mut out);
        }
    }
    out
}

/// 单条对照：名字非空、左右都存在、不是自反对照。
fn contrast_violations(
    contrast: &CandidateContrast,
    at: &str,
    names: &BTreeSet<&str>,
    out: &mut Vec<Repair>,
) {
    text(&contrast.kind, &format!("{at}.kind"), out);
    text(&contrast.left, &format!("{at}.left"), out);
    text(&contrast.right, &format!("{at}.right"), out);
    if let Some(meaning) = &contrast.shared_meaning {
        text(meaning, &format!("{at}.shared_meaning"), out);
    }
    if !names.contains(contrast.left.as_str()) {
        out.push(repair(
            "unknown_left",
            format!("{at}.left"),
            "reference a candidate in this observation",
        ));
    }
    if !names.contains(contrast.right.as_str()) {
        out.push(repair(
            "unknown_right",
            format!("{at}.right"),
            "reference a candidate in this observation",
        ));
    }
    if contrast.left == contrast.right {
        out.push(repair(
            "self_contrast",
            at,
            "a directional contrast needs two distinct candidates",
        ));
    }
}

/// 校验外部证据：身份必须逐面回显，数值必须有限，引用必须存在。
pub fn evaluation_input_violations(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
) -> Vec<Repair> {
    let mut out = Vec::new();
    let thresholds = &input.thresholds;
    for (name, value) in [
        ("tolerance", thresholds.tolerance),
        ("score_tolerance", thresholds.score_tolerance),
    ] {
        if !value.is_finite() || value < 0.0 {
            out.push(repair(
                "threshold",
                format!("thresholds.{name}"),
                "threshold must be finite and nonnegative",
            ));
        }
    }
    for (name, value) in [
        (
            "required_family_coverage",
            thresholds.required_family_coverage,
        ),
        ("coverage_min", thresholds.coverage_min),
        ("entropy_max", thresholds.entropy_max),
        ("residual_max", thresholds.residual_max),
    ] {
        if value.is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value)) {
            out.push(repair(
                "threshold",
                format!("thresholds.{name}"),
                "threshold must be finite and in [0, 1]",
            ));
        }
    }
    if let Some(residual) = input.residual_mass {
        if !residual.is_finite() || !(0.0..=1.0).contains(&residual) {
            out.push(repair(
                "residual_mass",
                "residual_mass",
                "measured residual mass must be finite and in [0, 1]",
            ));
        }
    }
    if let Some(expectation) = &input.expectation {
        text(&expectation.kind, "expectation.kind", &mut out);
        text(&expectation.source, "expectation.source", &mut out);
        for (field, name) in [("left", &expectation.left), ("right", &expectation.right)] {
            if let Some(name) = name {
                if !observation
                    .candidates
                    .iter()
                    .any(|candidate| &candidate.name == name)
                {
                    out.push(repair(
                        "expectation_candidate",
                        format!("expectation.{field}"),
                        "expectation candidate must occur in this observation",
                    ));
                }
            }
        }
    }
    if let Some(replay) = &input.replay {
        text(&replay.source, "replay.source", &mut out);
        identity_violations(
            &observation.identity(),
            &replay.identity,
            "replay.identity",
            &mut out,
        );
        if !replay.tolerance.is_finite() || replay.tolerance < 0.0 {
            out.push(repair(
                "replay_tolerance",
                "replay.tolerance",
                "replay tolerance must be finite and nonnegative",
            ));
        }
        if replay.scores.is_empty() && replay.differences.is_empty() {
            out.push(repair(
                "replay_empty",
                "replay",
                "supply at least one replay score or difference",
            ));
        }
        score_map_violations(observation, &replay.scores, "replay.scores", &mut out);
        differences_violations(
            observation,
            &replay.differences,
            "replay.differences",
            &mut out,
        );
    }
    if let Some(counterfactual) = &input.counterfactual {
        text(&counterfactual.source, "counterfactual.source", &mut out);
        identity_violations(
            &observation.identity(),
            &counterfactual.identity,
            "counterfactual.identity",
            &mut out,
        );
        if counterfactual.baseline.is_empty() && counterfactual.differences.is_empty() {
            out.push(repair(
                "counterfactual_empty",
                "counterfactual",
                "supply measured before/after scores or contrasts",
            ));
        }
        for name in counterfactual.baseline.keys() {
            if !counterfactual.intervention.contains_key(name) {
                out.push(repair(
                    "counterfactual_arm",
                    format!("counterfactual.baseline.{name}"),
                    "every baseline candidate needs a measured intervention score",
                ));
            }
        }
        for (name, after) in &counterfactual.intervention {
            if !counterfactual.baseline.contains_key(name) {
                out.push(repair(
                    "counterfactual_arm",
                    format!("counterfactual.intervention.{name}"),
                    "every intervention candidate needs a measured baseline score",
                ));
            }
            finite(
                *after,
                &format!("counterfactual.intervention.{name}"),
                &mut out,
            );
        }
        score_map_violations(
            observation,
            &counterfactual.baseline,
            "counterfactual.baseline",
            &mut out,
        );
        differences_violations(
            observation,
            &counterfactual.differences,
            "counterfactual.differences",
            &mut out,
        );
    }
    if let Some(baseline) = &input.baseline {
        text(&baseline.source, "baseline.source", &mut out);
        identity_violations(
            &observation.identity(),
            &baseline.identity,
            "baseline.identity",
            &mut out,
        );
        score_map_violations(observation, &baseline.scores, "baseline.scores", &mut out);
    }
    if let Some(family) = &input.family {
        family_violations(family, &mut out);
    }
    out
}

/// family 成员必须唯一、观测子集必须落在声明成员内。
fn family_violations(family: &FamilyEvidence, out: &mut Vec<Repair>) {
    text(&family.name, "family.name", out);
    if family.member_ids.is_empty() {
        out.push(repair(
            "family_empty",
            "family.member_ids",
            "declare nonempty family membership",
        ));
    }
    let members: BTreeSet<_> = family.member_ids.iter().collect();
    let observed: BTreeSet<_> = family.observed_ids.iter().collect();
    if members.len() != family.member_ids.len()
        || observed.len() != family.observed_ids.len()
        || !observed.is_subset(&members)
    {
        out.push(repair(
            "family_membership",
            "family.observed_ids",
            "observed ids must be a unique subset of declared members",
        ));
    }
    if let Some(source) = &family.source {
        text(source, "family.source", out);
    }
}

/// 外部证据的身份必须逐面回显当前 observation。
fn identity_violations(
    expected: &SemanticIdentity,
    actual: &SemanticIdentity,
    path: &str,
    out: &mut Vec<Repair>,
) {
    if expected != actual {
        out.push(repair("identity_mismatch", path, "external evidence must echo pathway, variable, model, context, unit, estimator, vocabulary, intermediate level and id"));
    }
}

/// 外部分数表里的每个名字都必须是本 observation 的候选，且分数有限。
fn score_map_violations(
    observation: &SemanticObservation,
    scores: &BTreeMap<String, f64>,
    path: &str,
    out: &mut Vec<Repair>,
) {
    for (name, value) in scores {
        if !observation
            .candidates
            .iter()
            .any(|candidate| &candidate.name == name)
        {
            out.push(repair(
                "unknown_candidate",
                format!("{path}.{name}"),
                "external scores must name a candidate in this observation",
            ));
        }
        finite(*value, &format!("{path}.{name}"), out);
    }
}

/// 差值键必须是 `left|right` 两个**不同**且存在的候选。
fn differences_violations(
    observation: &SemanticObservation,
    differences: &BTreeMap<String, f64>,
    path: &str,
    out: &mut Vec<Repair>,
) {
    for (key, value) in differences {
        let valid = key.split_once('|').is_some_and(|(left, right)| {
            left != right
                && observation
                    .candidates
                    .iter()
                    .any(|candidate| candidate.name == left)
                && observation
                    .candidates
                    .iter()
                    .any(|candidate| candidate.name == right)
        });
        if !valid {
            out.push(repair(
                "unknown_contrast",
                format!("{path}.{key}"),
                "difference keys must be distinct `left|right` candidates in this observation",
            ));
        }
        finite(*value, &format!("{path}.{key}"), out);
    }
}

/// 校验外部来源标识：六个字段都必须非空。
fn provenance(provenance: &SemanticProvenance, at: &str, out: &mut Vec<Repair>) {
    for (name, value) in [
        ("recorder", &provenance.recorder),
        ("model", &provenance.model),
        ("context", &provenance.context),
        ("projection", &provenance.projection),
        ("execution_id", &provenance.execution_id),
        ("vocabulary", &provenance.vocabulary),
    ] {
        text(value, &format!("{at}.{name}"), out);
    }
}

/// 非空文本检查。
fn text(value: &str, path: &str, out: &mut Vec<Repair>) {
    if value.trim().is_empty() {
        out.push(repair(
            "empty_text",
            path,
            "supply a nonempty external identifier or declare the limitation in meta",
        ));
    }
}

/// 有限数值检查：缺失必须写成缺失，不能写成 0。
fn finite(value: f64, path: &str, out: &mut Vec<Repair>) {
    if !value.is_finite() {
        out.push(repair(
            "nonfinite",
            path,
            "supply a finite score; missing evidence must be missing, not zero",
        ));
    }
}

fn repair(code: impl Into<String>, path: impl Into<String>, unlock: impl Into<String>) -> Repair {
    Repair {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}

