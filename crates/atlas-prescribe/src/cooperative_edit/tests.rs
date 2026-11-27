use super::*;
use crate::ideal::IdealInput;
use crate::ideal_traj::TrajInput;
use crate::stream::{SCHEMA_TOKEN_STREAM, STREAM_MAGIC};
use serde_json::json;
use sha2::{Digest, Sha256};

fn sample() -> (
    EditRecipe,
    TokenStreamArtifact,
    IdealArtifact,
    IdealTrajectoryArtifact,
) {
    let chapters = vec![vec![1u32, 2, 1, 2, 1, 3], vec![4, 1, 3], vec![5, 1, 2]];
    let mut bytes = STREAM_MAGIC.to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(6u32.to_le_bytes());
    for chapter in &chapters {
        bytes.extend((chapter.len() as u32).to_le_bytes());
        for id in chapter {
            bytes.extend(id.to_le_bytes());
        }
    }
    let stream = TokenStreamArtifact {
        schema: SCHEMA_TOKEN_STREAM.into(),
        vocab_size: 6,
        chapters,
        sha256: hex::encode(Sha256::digest(&bytes)),
        n_bytes: bytes.len(),
    };
    let input = IdealInput {
        model_id: "m",
        weight_hash: "w",
        declaration_hash: "d",
        corpus_id: "c",
        corpus_path: "chapters",
        corpus_fingerprint: "f",
        tokenizer_id: "t",
        train_chapters: 1,
        holdout_chapters: 2,
        tokens_per_char: None,
        order: 2,
        bootstrap_resamples: 4,
        created_at: "test".into(),
        probe: None,
    };
    let ideal = crate::ideal::build(&input, &stream.to_stream()).unwrap();
    let trajectory = crate::ideal_traj::build(
        &TrajInput {
            model_id: "m",
            weight_hash: "w",
            declaration_hash: "d",
            corpus_id: "c",
            corpus_path: "chapters",
            corpus_fingerprint: "f",
            tokenizer_id: "t",
            train_chapters: 1,
            holdout_chapters: 2,
            order: 1,
            threshold: 0.25,
            cap: 3,
            min_separation: 0.1,
            bootstrap_resamples: 4,
            created_at: "test".into(),
            probe: None,
        },
        &stream.to_stream(),
    )
    .unwrap();
    let recipe = serde_json::from_value(json!({
        "schema":SCHEMA_COOPERATIVE_EDIT_RECIPE,"id":"study","source":"held-out chapters",
        "regions":[{"id":"r","parameter":"p","rows":[0,1],"cols":[0,1]}],
        "cases":[
          {"id":"fit","split":"fit","role":"goal","group":"g","weight":1.0,"chapter":0,"position":0,"target":{"kind":"observed","length":2}},
          {"id":"val","split":"validation","role":"goal","group":"g","weight":1.0,"chapter":1,"position":1,"target":{"kind":"ideal_distribution"}},
          {"id":"audit","split":"audit","role":"retain","group":"g","weight":1.0,"chapter":2,"position":1,"target":{"kind":"ideal_trajectory"}}],
        "search":{"scales":[1.0],"rank":1,"max_order":1,"relative_cutoff":1e-8},
        "policy":{"min_gain":0.0,"max_global_regression":0.0,"max_group_regression":0.0,"max_case_regression":0.0,"numeric_tolerance":1e-8},
        "budget":{"max_forwards":100,"max_backwards":8,"max_elements":1,"max_candidates":4}
    })).unwrap();
    (recipe, stream, ideal, trajectory)
}

#[test]
fn materializes_only_the_prefix_and_reads_the_frozen_empirical_reference() {
    let (request, stream, ideal, traj) = sample();
    let study = materialize(&request, &stream, &ideal, &traj).unwrap();
    assert_eq!(study.references.unwrap().stream_sha256, stream.sha256);
    assert_eq!(study.cases[0].input_ids, [1]);
    assert_eq!(study.cases[0].accepted, [vec![2, 1]]);
    assert_eq!(study.cases[1].accepted, [vec![2], vec![3]]);
    let weights = study.cases[1].reference_weights.as_ref().unwrap();
    assert!((weights[0] - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(study.cases[2].reference_weights, None);
}

#[test]
fn rejects_stream_tampering_and_reference_or_partition_leaks() {
    let (mut request, mut stream, ideal, traj) = sample();
    stream.chapters[0][1] = 3;
    assert!(materialize(&request, &stream, &ideal, &traj).is_err());
    stream.chapters[0][1] = 2;
    request.cases[0].target = CaseTarget::IdealDistribution;
    assert!(materialize(&request, &stream, &ideal, &traj).is_err());
    request.cases[0].target = CaseTarget::Observed { length: 1 };
    request.cases[1].chapter = 0;
    assert!(materialize(&request, &stream, &ideal, &traj).is_err());
    request.cases[1].chapter = 2;
    assert!(materialize(&request, &stream, &ideal, &traj).is_err());
    request.cases[1].chapter = 1;
    let mut swapped = traj.clone();
    swapped.base.weight_hash = "another".into();
    assert!(materialize(&request, &stream, &ideal, &swapped).is_err());
}
