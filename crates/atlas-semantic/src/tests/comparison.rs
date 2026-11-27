//! 既有 `atlas.comparison/1` 的消费路径（feature `atlas-comparison`）。

use std::collections::BTreeMap;

use serde_json::Map;

use crate::{candidate_operand, compare_candidates, comparison_witness_violations};

use super::fixture_run;

fn witnesses() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("condition".to_string(), "fixture-condition-digest".to_string()),
        ("model".to_string(), "fixture-model-digest".to_string()),
        ("corpus".to_string(), "fixture-corpus-digest".to_string()),
        ("variable".to_string(), "fixture-variable-digest".to_string()),
    ])
}

/// 比较适配器必须把完整身份（含 model/context/vocabulary/projection）编进去，
/// 并且委托既有引擎判关系，而不是另写一套规则。
#[test]
fn existing_comparison_checks_full_semantic_identity() {
    use atlas_compute::compare::{ComparisonOutcome, RelationRef};

    let run = fixture_run();
    let observation = &run.observations[0];
    let left = candidate_operand(
        observation,
        &observation.candidates[0],
        "semantic-fixture-artifact",
        "planning-score",
        witnesses(),
    )
    .expect("operand");
    let right = candidate_operand(
        observation,
        &observation.candidates[0],
        "semantic-fixture-artifact-2",
        "planning-score-replay",
        witnesses(),
    )
    .expect("operand");
    assert_eq!(left.identity.model.as_deref(), Some("synthetic-not-a-model"));
    assert_eq!(left.identity.corpus.as_deref(), Some("fixture-context"));
    assert!(left
        .identity
        .estimator
        .contains("vocabulary=shared-human-labels-v1"));
    assert!(left
        .identity
        .variable
        .as_deref()
        .is_some_and(|variable| variable.contains("semantic_id=human-v1:planning")));
    assert_eq!(left.value, Some(0.8));

    let comparison = compare_candidates(
        "semantic.fixture",
        "equal_within_tolerance",
        RelationRef {
            relation: "equal_within_tolerance".to_string(),
            domain: "fixture candidate score".to_string(),
            tolerance: Some(1e-12),
            proof: None,
            meta: Map::new(),
        },
        left,
        right,
    );
    assert_eq!(
        comparison.relation_outcome,
        ComparisonOutcome::ApproximateWithinTolerance
    );
    assert_eq!(comparison.difference, Some(0.0));
    assert!(comparison_witness_violations(&comparison).is_empty());
}

/// 没有共享语义 id 的候选不能进比较：身份里写空串会把「没对齐」伪装成「同一个变量」。
#[test]
fn comparison_requires_shared_vocabulary_alignment() {
    let run = fixture_run();
    let mut observation = run.observations[0].clone();
    observation.alignment.remove("planning");
    let error = candidate_operand(
        &observation,
        &observation.candidates[0],
        "semantic-fixture-artifact",
        "planning-score",
        witnesses(),
    )
    .expect_err("missing alignment");
    assert!(error
        .iter()
        .any(|repair| repair.code == "candidate_alignment"));
}

/// 通路编码必须确定性且不把不同的 pathway 折成同一个字符串。
#[test]
fn pathway_encoding_is_deterministic_and_distinguishing() {
    let run = fixture_run();
    let observation = &run.observations[0];
    let first = candidate_operand(
        observation,
        &observation.candidates[0],
        "artifact",
        "output",
        witnesses(),
    )
    .expect("operand");
    let second = candidate_operand(
        observation,
        &observation.candidates[0],
        "artifact",
        "output",
        witnesses(),
    )
    .expect("operand");
    assert_eq!(first.identity.pathway, second.identity.pathway);
    assert_eq!(first.identity.pathway, "id=blocks.0.attn");

    let mut other = observation.clone();
    other.pathway.insert("id".to_string(), "blocks.1.attn".to_string());
    let third = candidate_operand(&other, &other.candidates[0], "artifact", "output", witnesses())
        .expect("operand");
    assert_ne!(first.identity.pathway, third.identity.pathway);
}
