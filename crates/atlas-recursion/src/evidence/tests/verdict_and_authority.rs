//! 裁定预览与权威边界的测试：预览由既有复算得出，权威恒为 proposal。

use super::*;

#[test]
fn verdict_preview_matches_recompute_verdict_value() {
    for (sources, expected) in [
        (
            vec![twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.1",
                &realized_report(),
            )],
            VERDICT_ACCEPTED_FOR_REVIEW,
        ),
        (
            vec![twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.2",
                &unrealized_report(),
            )],
            VERDICT_REJECTED,
        ),
        (vec![], VERDICT_UNDETERMINED),
    ] {
        let collection = collect(&["axis.norm_kind"], sources);
        let satisfied: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_SATISFIED)
            .map(|item| item.requirement.clone())
            .collect();
        let refuted: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_REFUTED)
            .map(|item| item.requirement.clone())
            .collect();
        let missing: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_MISSING)
            .map(|item| item.requirement.clone())
            .collect();
        assert_eq!(
            collection.verdict_preview,
            recompute_verdict_value(&satisfied, &refuted, &missing)
        );
        assert_eq!(collection.verdict_preview, expected);
    }
}

#[test]
fn authority_is_always_proposal() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    assert_eq!(collection.authority, IMPROVEMENT_AUTHORITY);
    assert_eq!(collection.provenance, collection.request.provenance);
}
