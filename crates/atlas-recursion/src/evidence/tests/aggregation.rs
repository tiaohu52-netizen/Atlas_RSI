//! 逐需求聚合口径的测试：反驳优先、全满足才满足、引用排序去重、计数守恒。

use super::*;

// ---- 聚合与计数 ----
#[test]
fn requirement_without_sources_is_missing_with_empty_reference() {
    let collection = collect(&["axis.norm_kind", "equivalence"], vec![]);
    for requirement in ["axis.norm_kind", "equivalence"] {
        let evidence = line(&collection, requirement);
        assert_eq!(evidence.status, EVIDENCE_MISSING);
        assert_eq!(evidence.reference, "");
        assert_eq!(reason_of(&collection, requirement), "缺上游证据");
    }
    assert_eq!(collection.counts.missing, 2);
    assert_eq!(collection.verdict_preview, VERDICT_UNDETERMINED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn any_refuted_source_wins_over_satisfied_ones() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.ok",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.bad",
                &divergent_measurement(),
            ),
        ],
    );
    let evidence = line(&collection, "equivalence");
    assert_eq!(evidence.status, EVIDENCE_REFUTED);
    assert_eq!(collection.counts.refuted, 1);
    assert_eq!(collection.counts.satisfied, 0);
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
    assert!(reason_of(&collection, "equivalence").contains(DIVERGENCE_NON_EQUIVALENT));
}

#[test]
fn all_satisfied_sources_aggregate_to_satisfied() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_SATISFIED);
    assert!(collection.uncollected.is_empty());
}

#[test]
fn satisfied_plus_missing_aggregates_to_missing() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &undetermined_measurement(),
            ),
        ],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert_eq!(collection.counts.missing, 1);
    assert_eq!(collection.verdict_preview, VERDICT_UNDETERMINED);
}

#[test]
fn references_are_sorted_deduped_and_joined() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(
        line(&collection, "equivalence").reference,
        "artifact:divergence.a;artifact:divergence.b"
    );
}

#[test]
fn missing_with_sources_keeps_their_references() {
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.3",
            &undetermined_measurement(),
        )],
    );
    assert_eq!(
        line(&collection, "equivalence").reference,
        "artifact:divergence.3"
    );
}

#[test]
fn counts_are_conserved_and_match_the_partition() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe", "equivalence", "envelope"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(collection.counts.requirements, 4);
    assert_eq!(collection.counts.satisfied, 2);
    assert_eq!(collection.counts.refuted, 1);
    assert_eq!(collection.counts.missing, 1);
    assert_eq!(
        collection.counts.satisfied + collection.counts.refuted + collection.counts.missing,
        collection.counts.requirements
    );
    assert_eq!(collection.evidence.len(), collection.counts.requirements);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn evidence_follows_the_proposal_requirement_order() {
    let collection = collect(
        &["envelope", "equivalence", "axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let order: Vec<&str> = collection
        .evidence
        .iter()
        .map(|item| item.requirement.as_str())
        .collect();
    assert_eq!(order, vec!["envelope", "equivalence", "axis.norm_kind"]);
}

#[test]
fn uncollected_lists_every_non_satisfied_requirement_in_order() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe", "equivalence"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
        ],
    );
    let uncollected: Vec<&str> = collection
        .uncollected
        .iter()
        .map(|item| item.requirement.as_str())
        .collect();
    assert_eq!(uncollected, vec!["axis.moe", "equivalence"]);
    assert!(collection
        .uncollected
        .iter()
        .all(|item| !item.reason.is_empty()));
}
