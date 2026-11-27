//! Fixture-driven tests for the semantic-candidate projection P0.
//!
//! 测试只使用公开 API；夹具明确声明「这是合成数据、不是模型实验」。

use std::collections::BTreeMap;

use serde_json::{json, Map};

use crate::*;

mod validation;

#[cfg(feature = "atlas-comparison")]
mod comparison;

fn provenance(execution_id: &str) -> SemanticProvenance {
    SemanticProvenance {
        recorder: "fixture-recorder".to_string(),
        model: "synthetic-not-a-model".to_string(),
        context: "fixture-context".to_string(),
        projection: "shared-candidate-mean-contrast-v1".to_string(),
        execution_id: execution_id.to_string(),
        vocabulary: "shared-human-labels-v1".to_string(),
        event_ref: Some("fixture:0".to_string()),
        meta: Map::new(),
    }
}

fn observation(id: &str, scores: &[(&str, f64)], masses: &[f64]) -> SemanticObservation {
    let candidates = scores
        .iter()
        .zip(masses)
        .enumerate()
        .map(|(index, ((name, score), mass))| SemanticCandidate {
            name: (*name).to_string(),
            score: *score,
            probability_mass: Some(*mass),
            support_refs: vec![format!("sample-{}", index % 2)],
            meta: Map::new(),
        })
        .collect::<Vec<_>>();
    // 只有默认词表里同时出现 planning / social 时才声明那条对照；
    // 自定义候选集不继承这个对照，避免指向不存在的候选。
    let names: Vec<&str> = scores.iter().map(|(name, _)| *name).collect();
    let contrasts = if names.contains(&"planning") && names.contains(&"social") {
        vec![CandidateContrast {
            kind: "means_difference".to_string(),
            left: "planning".to_string(),
            right: "social".to_string(),
            shared_meaning: Some("declared-vocabulary-contrast".to_string()),
            meta: Map::new(),
        }]
    } else {
        Vec::new()
    };
    SemanticObservation {
        id: id.to_string(),
        pathway: BTreeMap::from([("id".to_string(), "blocks.0.attn".to_string())]),
        variable: BTreeMap::from([("token".to_string(), "0".to_string())]),
        intermediate_level: "L1".to_string(),
        intermediate_id: "site:attn.out".to_string(),
        support_n: 4,
        unit: "semantic_score".to_string(),
        estimator: "shared_label_mean_v1".to_string(),
        direction: "higher".to_string(),
        mass_kind: "exclusive_full_vocabulary".to_string(),
        basis: "fixed_fixture_samples".to_string(),
        sample_refs: vec!["sample-0".to_string(), "sample-1".to_string()],
        target_kind: "shared_human_label".to_string(),
        alignment: scores
            .iter()
            .map(|(name, _)| ((*name).to_string(), format!("human-v1:{name}")))
            .collect(),
        candidates,
        contrasts,
        provenance: provenance("fixture-exec-0"),
        meta: Map::new(),
    }
}

fn fixture_run() -> SemanticRun {
    SemanticRun::new(
        "fixture-0",
        provenance("fixture-exec-0"),
        vec![observation(
            "obs-0",
            &[("planning", 0.8), ("social", 0.2)],
            &[0.6, 0.3],
        )],
    )
}

fn complete_input(observation: &SemanticObservation) -> SemanticEvaluationInput {
    SemanticEvaluationInput {
        expectation: Some(SemanticExpectation {
            kind: "vocabulary_order".to_string(),
            left: Some("planning".to_string()),
            right: Some("social".to_string()),
            relation: "ordered".to_string(),
            source: "fixture-human-vocabulary-v1".to_string(),
            meta: Map::new(),
        }),
        replay: Some(SemanticReplay {
            source: "independent-fixture-replay".to_string(),
            identity: observation.identity(),
            scores: BTreeMap::from([("planning".to_string(), 0.8), ("social".to_string(), 0.2)]),
            differences: BTreeMap::from([("planning|social".to_string(), 0.6)]),
            tolerance: 1e-12,
        }),
        counterfactual: Some(SemanticCounterfactual {
            source: "external-fixture-response".to_string(),
            identity: observation.identity(),
            execution_validated: true,
            baseline: BTreeMap::from([("planning".to_string(), 0.7), ("social".to_string(), 0.2)]),
            intervention: BTreeMap::from([
                ("planning".to_string(), 0.8),
                ("social".to_string(), 0.1),
            ]),
            differences: BTreeMap::new(),
        }),
        baseline: Some(SemanticBaseline {
            source: "fixture-checkpoint-before".to_string(),
            identity: observation.identity(),
            scores: BTreeMap::from([("planning".to_string(), 0.5), ("social".to_string(), 0.3)]),
        }),
        family: Some(FamilyEvidence {
            name: "all-fixture-cases".to_string(),
            member_ids: vec!["obs-0".to_string(), "obs-1".to_string()],
            observed_ids: vec!["obs-0".to_string()],
            source: Some("fixture-family-v1".to_string()),
        }),
        residual_mass: Some(0.1),
        alignment_assessed: true,
        thresholds: SemanticThresholds {
            support_cut: Some(2),
            required_family_coverage: Some(0.5),
            coverage_min: Some(0.8),
            entropy_max: Some(0.95),
            residual_max: Some(0.2),
            ..SemanticThresholds::default()
        },
        meta: Map::from_iter([(
            "confidence_mapping".to_string(),
            json!({"kind":"exp_negative_max_deviation", "scale":1.0}),
        )]),
    }
}

fn inputs_for(run: &SemanticRun, input: SemanticEvaluationInput) -> BTreeMap<String, SemanticEvaluationInput> {
    BTreeMap::from([(run.observations[0].id.clone(), input)])
}

#[test]
fn full_fixture_has_all_dimensions_and_preserves_mass_entropy_and_mean() {
    let run = fixture_run();
    let inputs = inputs_for(&run, complete_input(&run.observations[0]));
    let projections = project_run(&run, &inputs).expect("valid projection");
    assert_eq!(projections.len(), 1);
    let projection = &projections[0];
    assert_eq!(projection.schema, SCHEMA_SEMANTIC_PROJECTION);
    assert_eq!(projection.status, SemanticStatus::Ok);
    assert_eq!(projection.diagnostics.len(), 7);
    assert_eq!(projection.top_candidates[0].name, "planning");
    assert!((projection.mean_score - 0.5).abs() < 1e-12);
    assert!((projection.mean_contrast["planning"] - 0.3).abs() < 1e-12);
    assert!((projection.mean_contrast["social"] + 0.3).abs() < 1e-12);
    assert!((projection.candidate_coverage - 0.9).abs() < 1e-12);
    assert!((projection.normalized_mass["planning"] - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(projection.residual_mass, Some(0.1));
    assert!(projection.candidate_entropy > 0.9);
    assert_eq!(projection.sufficient_coverage, Some(true));

    let evaluation = evaluate_run(&run, &inputs).expect("valid evaluation");
    assert_eq!(evaluation[0].schema, SCHEMA_SEMANTIC_EVALUATION);
    assert_eq!(evaluation[0].diagnostics.len(), 7);
    assert!(
        evaluation[0]
            .diagnostic("replay_deviation")
            .and_then(|item| item.value)
            .is_some_and(|value| value <= 1e-12)
    );
    assert!(
        evaluation[0]
            .diagnostic("realization_confidence")
            .and_then(|item| item.value)
            .is_some_and(|value| (value - 1.0).abs() < 1e-12)
    );
}

#[test]
fn residual_is_not_invented_and_coverage_stays_unknown() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.residual_mass = None;
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.residual_mass, None);
    // residual_max 门限在但 residual 未测：无法裁定，不是失败也不是通过。
    assert_eq!(projection.sufficient_coverage, None);
    let structure = projection
        .diagnostics
        .iter()
        .find(|item| item.key == "structure_share")
        .expect("structure_share");
    assert_eq!(structure.status, SemanticStatus::Partial);
    assert_eq!(structure.missing.len(), 1);
    assert_eq!(structure.missing[0].code, "residual_mass");
}

#[test]
fn insufficient_support_and_family_coverage_are_explicit_failures() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.thresholds.support_cut = Some(5);
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.sufficient_coverage, Some(false));

    let mut input = complete_input(&run.observations[0]);
    input.thresholds.required_family_coverage = Some(0.75);
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.sufficient_coverage, Some(false));
}

#[test]
fn residual_threshold_without_measured_residual_is_unknown_not_failure() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.thresholds.residual_max = Some(0.1);
    input.residual_mass = None;
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.sufficient_coverage, None);
}

#[test]
fn no_threshold_means_no_coverage_verdict() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.thresholds = SemanticThresholds::default();
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.sufficient_coverage, None);
}

#[test]
fn negative_scores_are_not_softmaxed_into_an_explanation() {
    let run = SemanticRun::new(
        "negative",
        provenance("fixture-exec-0"),
        vec![observation(
            "obs-0",
            &[("planning", -0.2), ("social", -0.8)],
            &[0.5, 0.4],
        )],
    );
    let projection = &project_run(&run, &BTreeMap::new()).expect("negative scores are valid")[0];
    assert!((projection.mean_score + 0.5).abs() < 1e-12);
    assert!((projection.candidate_coverage - 0.9).abs() < 1e-12);
    assert_eq!(projection.top_candidates[0].name, "planning");
    assert!((projection.normalized_mass["planning"] - 5.0 / 9.0).abs() < 1e-12);
}

#[test]
fn missing_evidence_is_missing_not_zero_or_success() {
    let run = fixture_run();
    let projection = &project_run(&run, &BTreeMap::new()).expect("projection without inputs")[0];
    // 没有可选证据时不能报 ok：七维里至少一维是 needs_backend（反事实）。
    assert_eq!(projection.status, SemanticStatus::NeedsBackend);
    assert_eq!(projection.diagnostics.len(), 7);
    for key in [
        "expected_behavior",
        "replay_deviation",
        "realization_confidence",
        "training_change",
        "realization_direction",
    ] {
        let diagnostic = projection
            .diagnostics
            .iter()
            .find(|item| item.key == key)
            .expect(key);
        assert_eq!(diagnostic.status, SemanticStatus::Missing, "{key}");
        assert_eq!(diagnostic.value, None, "{key} 不能给缺失证据编造数值");
    }
    let counterfactual = projection
        .diagnostics
        .iter()
        .find(|item| item.key == "counterfactual_effect")
        .expect("counterfactual_effect");
    assert_eq!(counterfactual.status, SemanticStatus::NeedsBackend);
    assert_eq!(counterfactual.value, None);
}

#[test]
fn counterfactual_needs_measured_execution() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input
        .counterfactual
        .as_mut()
        .expect("counterfactual")
        .execution_validated = false;
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    let diagnostic = projection
        .diagnostics
        .iter()
        .find(|item| item.key == "counterfactual_effect")
        .expect("counterfactual_effect");
    assert_eq!(diagnostic.status, SemanticStatus::NeedsBackend);
    assert_eq!(diagnostic.value, None);
}

#[test]
fn mismatched_counterfactual_identity_cannot_generate_effect() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input
        .counterfactual
        .as_mut()
        .expect("counterfactual")
        .identity
        .variable = "{\"token\":\"1\"}".to_string();
    let violations = project_run(&run, &inputs_for(&run, input)).expect_err("identity mismatch");
    assert!(
        violations
            .iter()
            .any(|repair| repair.code == "identity_mismatch")
    );
}

#[test]
fn replay_from_another_model_or_context_is_not_the_same_quantity() {
    let run = fixture_run();
    for (label, mutate) in [
        (
            "model",
            (|identity: &mut SemanticIdentity| identity.model = "other-model".to_string())
                as fn(&mut SemanticIdentity),
        ),
        ("context", |identity: &mut SemanticIdentity| {
            identity.context = "other-prompt".to_string()
        }),
    ] {
        let mut input = complete_input(&run.observations[0]);
        mutate(&mut input.replay.as_mut().expect("replay").identity);
        let violations = project_run(&run, &inputs_for(&run, input)).expect_err(label);
        assert!(
            violations.iter().any(|repair| repair.code == "identity_mismatch"
                && repair.path.ends_with("replay.identity")),
            "{label}: {violations:?}"
        );
    }
}

#[test]
fn names_are_not_alignment_or_training_identity() {
    let mut run = fixture_run();
    run.observations[0].alignment.insert(
        "planning".to_string(),
        "different-human-label:planning".to_string(),
    );
    let mut input = complete_input(&run.observations[0]);
    input.alignment_assessed = false;
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid run")[0];
    let change = projection
        .diagnostics
        .iter()
        .find(|item| item.key == "training_change")
        .expect("change");
    assert_eq!(change.status, SemanticStatus::Missing);
    assert_eq!(change.value, None);
}

#[test]
fn empty_replay_is_missing_not_zero_deviation() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    let replay = input.replay.as_mut().expect("fixture replay");
    replay.scores.clear();
    replay.differences.clear();
    // 输入闸先拒；即使绕过闸门直接跑 QC，也只能是 Missing 且无分值。
    let error = project_run(&run, &inputs_for(&run, input.clone())).expect_err("empty replay");
    assert!(error.iter().any(|repair| repair.code == "replay_empty"));
    let diagnostics = crate::qc::diagnostics(
        &run.observations[0],
        &input,
        &BTreeMap::new(),
        0.0,
        0.0,
        None,
    );
    let diagnostic = diagnostics
        .iter()
        .find(|item| item.key == "replay_deviation")
        .expect("replay_deviation");
    assert_eq!(diagnostic.status, SemanticStatus::Missing);
    assert!(diagnostic.value.is_none(), "空 replay 不是零偏差");
}

#[test]
fn expectation_with_missing_candidate_is_missing_not_zero() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.expectation.as_mut().expect("expectation").left = Some("absent".to_string());
    let error = project_run(&run, &inputs_for(&run, input.clone())).expect_err("unknown candidate");
    assert!(error
        .iter()
        .any(|repair| repair.code == "expectation_candidate"));
    let diagnostics = crate::qc::diagnostics(
        &run.observations[0],
        &input,
        &BTreeMap::new(),
        0.0,
        0.0,
        None,
    );
    let diagnostic = diagnostics
        .iter()
        .find(|item| item.key == "expected_behavior")
        .expect("expected_behavior");
    assert_eq!(diagnostic.status, SemanticStatus::Missing);
    assert!(diagnostic.value.is_none());
}

#[test]
fn non_finite_derived_values_are_rejected_not_nulled() {
    let run = SemanticRun::new(
        "overflow",
        provenance("fixture-exec-0"),
        vec![observation(
            "obs-0",
            &[("planning", 1e308), ("social", 1e308)],
            &[0.5, 0.3],
        )],
    );
    let error = project_run(&run, &BTreeMap::new()).expect_err("派生值溢出必须被拒");
    assert!(
        error
            .iter()
            .any(|repair| repair.code == "nonfinite_projection"),
        "{error:?}"
    );
}

#[test]
fn projection_derived_fields_respect_their_boundaries() {
    let single = SemanticRun::new(
        "single",
        provenance("fixture-exec-0"),
        vec![observation("obs-0", &[("only", 2.5)], &[0.4])],
    );
    let projection = &project_run(&single, &BTreeMap::new()).expect("single candidate projects")[0];
    assert_eq!(projection.candidate_count, 1);
    assert_eq!(projection.mean_contrast["only"], 0.0);
    assert_eq!(projection.candidate_entropy, 0.0);
    assert_eq!(projection.normalized_mass["only"], 1.0);
    assert_eq!(projection.top_candidates.len(), 1);

    // 平局按名字升序；归一化质量和恒等于 1；熵落在 [0, 1]。
    let tied = SemanticRun::new(
        "tied",
        provenance("fixture-exec-0"),
        vec![observation(
            "obs-0",
            &[("beta", 1.0), ("alpha", 1.0), ("gamma", 0.5)],
            &[0.3, 0.3, 0.2],
        )],
    );
    let projection = &project_run(&tied, &BTreeMap::new()).expect("tied scores project")[0];
    let order: Vec<&str> = projection
        .top_candidates
        .iter()
        .map(|candidate| candidate.name.as_str())
        .collect();
    assert_eq!(order, ["alpha", "beta", "gamma"]);
    let total: f64 = projection.normalized_mass.values().sum();
    assert!((total - 1.0).abs() < 1e-12);
    assert!((0.0..=1.0).contains(&projection.candidate_entropy));

    // direction=lower 时排序按「越小越靠前」，均值对照仍用原始分数。
    let mut lowered = fixture_run();
    lowered.observations[0].direction = "lower".to_string();
    let projection = &project_run(&lowered, &BTreeMap::new()).expect("lower direction projects")[0];
    assert_eq!(projection.top_candidates[0].name, "social");
    assert!((projection.mean_contrast["planning"] - 0.3).abs() < 1e-12);
}

#[test]
fn missing_and_partial_candidate_mass_are_rejected_not_zero_filled() {
    let run = fixture_run();
    let mut partial = run.clone();
    partial.observations[0].candidates[1].probability_mass = None;
    let error = project_run(&partial, &BTreeMap::new()).expect_err("partial mass");
    assert!(error.iter().any(|repair| repair.code == "probability_mass"));

    let mut absent = run.clone();
    for candidate in &mut absent.observations[0].candidates {
        candidate.probability_mass = None;
    }
    let error = project_run(&absent, &BTreeMap::new()).expect_err("absent mass");
    assert!(error
        .iter()
        .any(|repair| repair.code == "probability_mass_total"));
}

#[test]
fn status_aggregation_prefers_the_strongest_defect() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    input.counterfactual = None;
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    // 反事实缺证据 → needs_backend 比 missing/ok 更强。
    assert_eq!(projection.status, SemanticStatus::NeedsBackend);
}

/// 旧夹具没有 model/context 身份面时，必须是「身份不符」而不是默默放行。
#[test]
fn identity_without_model_or_context_is_rejected() {
    let run = fixture_run();
    let mut input = complete_input(&run.observations[0]);
    let mut identity = input.replay.as_mut().expect("replay").identity.clone();
    identity.model = String::new();
    identity.context = String::new();
    input.replay.as_mut().expect("replay").identity = identity;
    let error = project_run(&run, &inputs_for(&run, input)).expect_err("empty identity facets");
    assert!(error.iter().any(|repair| repair.code == "identity_mismatch"));
}

#[test]
fn projection_carries_the_audit_minimum() {
    let run = fixture_run();
    let input = complete_input(&run.observations[0]);
    let thresholds = input.thresholds.clone();
    let projection = &project_run(&run, &inputs_for(&run, input)).expect("valid projection")[0];
    assert_eq!(projection.model, "synthetic-not-a-model");
    assert_eq!(projection.context, "fixture-context");
    assert_eq!(projection.execution_id, "fixture-exec-0");
    assert_eq!(projection.projection, "shared-candidate-mean-contrast-v1");
    assert_eq!(projection.unit, "semantic_score");
    assert_eq!(projection.direction, "higher");
    assert_eq!(projection.mass_kind, "exclusive_full_vocabulary");
    assert_eq!(projection.basis, "fixed_fixture_samples");
    assert_eq!(projection.sample_refs, vec!["sample-0".to_string(), "sample-1".to_string()]);
    assert_eq!(projection.alignment["planning"], "human-v1:planning");
    assert_eq!(projection.thresholds, thresholds);
}

#[test]
fn deterministic_wire_roundtrip() {
    let run = fixture_run();
    let inputs = inputs_for(&run, complete_input(&run.observations[0]));
    let projection = &project_run(&run, &inputs).expect("valid projection")[0];
    let first = serde_json::to_string(projection).expect("serialize");
    let second = serde_json::to_string(projection).expect("serialize again");
    assert_eq!(first, second);
    let restored: SemanticProjection = serde_json::from_str(&first).expect("deserialize");
    assert_eq!(&restored, projection);
    let evaluation = &evaluate_run(&run, &inputs).expect("valid evaluation")[0];
    let restored: SemanticEvaluation =
        serde_json::from_str(&serde_json::to_string(evaluation).expect("serialize"))
            .expect("deserialize");
    assert_eq!(&restored, evaluation);
}

#[test]
fn repair_type_is_serializable() {
    let repair = Repair {
        code: "code".to_string(),
        path: "path".to_string(),
        unlock: "unlock".to_string(),
    };
    let restored: Repair =
        serde_json::from_str(&serde_json::to_string(&repair).expect("serialize")).expect("parse");
    assert_eq!(restored, repair);
}

#[cfg(feature = "schema")]
#[test]
fn schema_adapters_are_generated_from_the_rust_contract() {
    use crate::schema::{schema_of, SCHEMA_IDS, SCHEMA_KINDS};

    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        let (mapped, id) = SCHEMA_IDS
            .iter()
            .find(|(name, _)| *name == kind)
            .expect("每个 kind 都要有 schema id");
        assert_eq!(*mapped, kind);
        assert!(id.starts_with("atlas.semantic_"));
        let schema = schema_of(kind).expect("schema generated from Rust types");
        assert!(
            schema.get("properties").is_some() || schema.get("additionalProperties").is_some(),
            "{kind} 必须有字段定义或开放映射"
        );
    }
    assert!(schema_of("unknown_kind").is_none());
}
