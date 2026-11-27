//! Deterministic candidate-score projection and conservative quality controls.
//!
//! `structure_share` reports mean candidate contrast, full-vocabulary mass
//! coverage, normalized candidate entropy, and externally measured residual mass.
//! It never substitutes the latter three for one another.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::qc::{
    candidate_mass, coverage_sufficiency, diagnostics, diagnostics_status, directed_score,
    normalized_entropy, repair,
};
use crate::{
    Diagnostic, Repair, SCHEMA_SEMANTIC_EVALUATION, SCHEMA_SEMANTIC_PROJECTION,
    SemanticCandidate, SemanticEvaluation, SemanticEvaluationInput, SemanticObservation,
    SemanticRun, SemanticStatus,
};

/// One observation's human semantic-candidate projection.
///
/// This is not a model-token distribution, a hidden-state explanation, a causal
/// result, an action, or a claim about consciousness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticProjection {
    /// `atlas.semantic_projection/1`.
    pub schema: String,
    /// Source run id.
    pub run_id: String,
    /// Source observation id.
    pub observation_id: String,
    /// Exact source pathway selector.
    pub pathway: BTreeMap<String, String>,
    /// Exact source subject/input selector.
    pub variable: BTreeMap<String, String>,
    /// Level of the observed intermediate signal.
    pub intermediate_level: String,
    /// Id of the observed intermediate signal.
    pub intermediate_id: String,
    /// Versioned shared human vocabulary.
    pub vocabulary: String,
    /// External candidate-score estimator.
    pub estimator: String,
    /// 原实现未在会话片段中出现； 缺了它们，单条投影无法独立回答「测的是哪个模型/上下文、按什么单位与方向、 质量语义是什么、覆盖了哪些样本、用了哪些门限」。 Backend artifact identity the scores were measured from.
    pub model: String,
    /// External prompt or corpus identity the scores were measured under.
    pub context: String,
    /// Materialization / replay identity that produced the source observation.
    pub execution_id: String,
    /// Frozen projection rule identity and version.
    pub projection: String,
    /// Common unit of the candidate scores.
    pub unit: String,
    /// Ranking convention (`higher` or `lower`).
    pub direction: String,
    /// Mass semantics of the source observation.
    pub mass_kind: String,
    /// Measurement basis for support and uncertainty.
    pub basis: String,
    /// Source measurement identities retained by the backend.
    #[serde(default)]
    pub sample_refs: Vec<String>,
    /// Candidate name to explicit shared-vocabulary semantic id.
    #[serde(default)]
    pub alignment: BTreeMap<String, String>,
    /// Effective thresholds used for this projection; omitted values were not judged.
    #[serde(default)]
    pub thresholds: crate::SemanticThresholds,
    /// `shared_human_label`.
    pub target_kind: String,
    /// Number of declared candidates.
    pub candidate_count: usize,
    /// External input support count.
    pub support_n: u64,
    /// Mean candidate-score contrast against the candidate mean, in score units.
    pub mean_contrast: BTreeMap<String, f64>,
    /// Mean of the observed candidate scores.
    pub mean_score: f64,
    /// Measured fraction of full-vocabulary mass in this candidate set.
    pub candidate_coverage: f64,
    /// Entropy over candidate mass normalized to [0, 1], natural logarithm.
    pub candidate_entropy: f64,
    /// Normalized candidate mass; distinct from score and residual mass.
    pub normalized_mass: BTreeMap<String, f64>,
    /// Measured mass outside the candidate set; missing is never zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_mass: Option<f64>,
    /// Deterministically ranked candidate scores under the common direction.
    pub top_candidates: Vec<SemanticCandidate>,
    /// Declared semantic contrasts.
    pub contrasts: Vec<crate::CandidateContrast>,
    /// Requested support/coverage verdict; `None` means unknown or not requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sufficient_coverage: Option<bool>,
    /// Seven quality-control dimensions.
    pub diagnostics: Vec<Diagnostic>,
    /// Aggregate QC state, not a semantic correctness verdict.
    pub status: SemanticStatus,
    /// Open source metadata and explicit interpretation limit.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.semantic_projection_set/1`: one run's candidate-only projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticProjectionSet {
    /// `atlas.semantic_projection_set/1`.
    pub schema: String,
    /// Source run identity; projections stay bound to it.
    pub run_id: String,
    /// Candidate-only projections in observation order.
    pub projections: Vec<SemanticProjection>,
}

impl SemanticProjectionSet {
    /// Bind projections to their source run and the registered schema id.
    pub fn new(run_id: impl Into<String>, projections: Vec<SemanticProjection>) -> Self {
        Self {
            schema: crate::SCHEMA_SEMANTIC_PROJECTION_SET.into(),
            run_id: run_id.into(),
            projections,
        }
    }
}

/// Project all observations or return all deterministic input defects.
pub fn project_run(
    run: &SemanticRun,
    inputs: &BTreeMap<String, SemanticEvaluationInput>,
) -> Result<Vec<SemanticProjection>, Vec<Repair>> {
    let violations = crate::semantic_violations(run);
    if !violations.is_empty() {
        return Err(violations);
    }
    let mut violations = Vec::new();
    for (id, input) in inputs {
        let Some(observation) = run
            .observations
            .iter()
            .find(|observation| &observation.id == id)
        else {
            violations.push(repair(
                "unknown_evaluation_input",
                format!("inputs.{id}"),
                "quality evidence must reference an observation in this run",
            ));
            continue;
        };
        let path = format!("inputs.{id}");
        violations.extend(
            crate::evaluation_input_violations(observation, input)
                .into_iter()
                .map(|mut repair| {
                    repair.path = format!("{path}.{}", repair.path);
                    repair
                }),
        );
    }
    if !violations.is_empty() {
        return Err(violations);
    }
    run.observations
        .iter()
        .map(|observation| project_observation(run, observation, inputs.get(&observation.id)))
        .collect()
}

/// Project one observation while retaining all source identities.
pub fn project_observation(
    run: &SemanticRun,
    observation: &SemanticObservation,
    input: Option<&SemanticEvaluationInput>,
) -> Result<SemanticProjection, Vec<Repair>> {
    let single_run = SemanticRun::new(
        run.run_id.clone(),
        run.projection.clone(),
        vec![observation.clone()],
    );
    let violations = crate::semantic_violations(&single_run);
    if !violations.is_empty() {
        return Err(violations);
    }
    let input = input.cloned().unwrap_or_default();
    let violations = crate::evaluation_input_violations(observation, &input);
    if !violations.is_empty() {
        return Err(violations);
    }
    let mean_score = observation
        .candidates
        .iter()
        .map(|candidate| candidate.score)
        .sum::<f64>()
        / observation.candidates.len() as f64;
    let mean_contrast = observation
        .candidates
        .iter()
        .map(|candidate| (candidate.name.clone(), candidate.score - mean_score))
        .collect();
    let (candidate_coverage, normalized_mass) = candidate_mass(observation)?;
    let candidate_entropy = normalized_entropy(&normalized_mass);
    let sufficient_coverage =
        coverage_sufficiency(observation, &input, candidate_coverage, candidate_entropy);
    let diagnostics = diagnostics(
        observation,
        &input,
        &mean_contrast,
        candidate_coverage,
        candidate_entropy,
        sufficient_coverage,
    );
    let status = diagnostics_status(&diagnostics);
    let mut top_candidates = observation.candidates.clone();
    top_candidates.sort_by(|left, right| {
        directed_score(right.score, &observation.direction)
            .total_cmp(&directed_score(left.score, &observation.direction))
            .then_with(|| left.name.cmp(&right.name))
    });
    let mut meta = observation.meta.clone();
    meta.insert(
        "projection_note".to_string(),
        Value::String(
            "human semantic candidate projection; not hidden-state identity or consciousness"
                .to_string(),
        ),
    );
    // 最后一道闸：派生值必须有限。`serde_json` 在 Value 化时会把 inf/NaN 静默
    // 变成 null（不会报错），那等于把「算不出来」伪装成「没提供」——只能显式检查。
    let mut nonfinite: Vec<String> = Vec::new();
    for (path, value) in [
        ("mean_score", mean_score),
        ("candidate_coverage", candidate_coverage),
        ("candidate_entropy", candidate_entropy),
    ] {
        if !value.is_finite() {
            nonfinite.push(path.to_string());
        }
    }
    for (name, value) in &mean_contrast {
        if !value.is_finite() {
            nonfinite.push(format!("mean_contrast.{name}"));
        }
    }
    for (name, value) in &normalized_mass {
        if !value.is_finite() {
            nonfinite.push(format!("normalized_mass.{name}"));
        }
    }
    for diagnostic in &diagnostics {
        if diagnostic.value.is_some_and(|value| !value.is_finite()) {
            nonfinite.push(format!("diagnostics.{}", diagnostic.key));
        }
    }
    if !nonfinite.is_empty() {
        return Err(nonfinite
            .into_iter()
            .map(|path| {
                repair(
                    "nonfinite_projection",
                    path,
                    "rescale or split the scores so derived values stay finite; a null is not a measurement",
                )
            })
            .collect());
    }
    Ok(SemanticProjection {
        schema: SCHEMA_SEMANTIC_PROJECTION.to_string(),
        run_id: run.run_id.clone(),
        observation_id: observation.id.clone(),
        pathway: observation.pathway.clone(),
        variable: observation.variable.clone(),
        intermediate_level: observation.intermediate_level.clone(),
        intermediate_id: observation.intermediate_id.clone(),
        vocabulary: observation.provenance.vocabulary.clone(),
        estimator: observation.estimator.clone(),
        model: observation.provenance.model.clone(),
        context: observation.provenance.context.clone(),
        execution_id: observation.provenance.execution_id.clone(),
        projection: observation.provenance.projection.clone(),
        unit: observation.unit.clone(),
        direction: observation.direction.clone(),
        mass_kind: observation.mass_kind.clone(),
        basis: observation.basis.clone(),
        sample_refs: observation.sample_refs.clone(),
        alignment: observation.alignment.clone(),
        thresholds: input.thresholds.clone(),
        target_kind: "shared_human_label".to_string(),
        candidate_count: observation.candidates.len(),
        support_n: observation.support_n,
        mean_contrast,
        mean_score,
        candidate_coverage,
        candidate_entropy,
        normalized_mass,
        residual_mass: input.residual_mass,
        top_candidates,
        contrasts: observation.contrasts.clone(),
        sufficient_coverage,
        diagnostics,
        status,
        meta,
    })
}

/// Evaluate all seven dimensions without requiring them to be fabricated.
pub fn evaluate_run(
    run: &SemanticRun,
    inputs: &BTreeMap<String, SemanticEvaluationInput>,
) -> Result<Vec<SemanticEvaluation>, Vec<Repair>> {
    project_run(run, inputs).map(|projections| {
        projections
            .into_iter()
            .map(|projection| SemanticEvaluation {
                schema: SCHEMA_SEMANTIC_EVALUATION.to_string(),
                run_id: projection.run_id,
                observation_id: projection.observation_id,
                status: projection.status,
                vocabulary: projection.vocabulary,
                support_n: projection.support_n,
                diagnostics: projection.diagnostics,
                meta: projection.meta,
            })
            .collect()
    })
}
