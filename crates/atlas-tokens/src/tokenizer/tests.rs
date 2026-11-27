use super::*;

fn vocab(items: &[(u32, &str)]) -> Vec<VocabEntry> {
    items.iter().map(|(id, token)| VocabEntry { id: *id, token: (*token).into() }).collect()
}

#[test]
fn census_reports_sparse_and_duplicate_vocab_and_merge_closure() {
    let report = artifact_census(&ArtifactCensusRequest {
        vocab: Some(vocab(&[(0, "a"), (2, "b"), (2, "b"), (3, "ab")])),
        merges: Some(vec![
            MergeRule { left: "a".into(), right: "b".into(), result: "ab".into() },
            MergeRule { left: "x".into(), right: "b".into(), result: "z".into() },
            MergeRule { left: "a".into(), right: "b".into(), result: "missing".into() },
        ]),
        added_tokens: None, byte_alphabet: None,
    });
    let vocab = report.vocab.unwrap();
    assert_eq!(vocab.id_holes, vec![1]);
    assert_eq!(vocab.duplicate_ids, vec![2]);
    assert_eq!(vocab.duplicate_tokens, vec!["b"]);
    let merges = report.merges.unwrap();
    assert_eq!(merges.missing_component_count, 1);
    assert_eq!(merges.missing_result_count, 1);
    assert_eq!(merges.non_closed_rule_indices, vec![1, 2]);
    assert_eq!(report.byte_alphabet_status, ArtifactStatus::MissingInput);
    assert!(report.byte_alphabet.is_none());
}

#[test]
fn census_checks_added_token_conflicts_and_byte_mapping_only_when_supplied() {
    let report = artifact_census(&ArtifactCensusRequest {
        vocab: Some(vocab(&[(1, "normal"), (2, "same")])), merges: None,
        added_tokens: Some(vec![AddedToken { id: 1, content: "special".into() }, AddedToken { id: 3, content: "same".into() }, AddedToken { id: 3, content: "same".into() }]),
        byte_alphabet: Some(vec![ByteTokenMapping { byte: 0, token: "x".into() }, ByteTokenMapping { byte: 0, token: "y".into() }]),
    });
    let added = report.added_tokens.unwrap();
    assert_eq!(added.id_conflicts, vec![1]);
    assert_eq!(added.content_conflicts, vec!["same"]);
    assert_eq!(added.duplicate_added_ids, vec![3]);
    assert_eq!(report.byte_alphabet.unwrap().duplicate_bytes, vec![0]);
}

#[test]
fn overlap_defines_empty_sets_as_missing_metrics_and_deduplicates() {
    let empty = artifact_overlap(&ArtifactOverlapRequest { left: Some(vec![]), right: Some(vec![]) });
    assert_eq!(empty.status, ArtifactStatus::Available);
    assert_eq!(empty.jaccard, None);
    let overlap = artifact_overlap(&ArtifactOverlapRequest { left: Some(vec!["a".into(), "a".into(), "b".into()]), right: Some(vec!["a".into()]) });
    assert_eq!(overlap.jaccard, Some(0.5));
    assert_eq!(overlap.containment, Some(1.0));
}

#[test]
fn sample_estimate_never_invents_missing_counts() {
    let missing = estimate_sample(&SampleEstimateRequest { token_ids: None, sample_text: Some("é".into()), renderer_token_count: None });
    assert_eq!(missing.status, ArtifactStatus::MissingInput);
    assert_eq!(missing.observed_token_count, None);
    assert_eq!(missing.sample_utf8_bytes, Some(2));
    let supplied = estimate_sample(&SampleEstimateRequest { token_ids: Some(vec![4, 5]), sample_text: Some("é".into()), renderer_token_count: Some(3) });
    assert_eq!(supplied.observed_minus_renderer, Some(-1));
}
