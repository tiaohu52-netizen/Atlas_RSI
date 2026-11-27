use super::*;

fn fixture() -> RetrievalCase {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/specimen_lab/retrieval-trained.json"
    )))
    .unwrap()
}

#[test]
fn frozen_siblings_are_measured_on_the_same_unseen_mappings_and_three_physical_arms() {
    let spec = fixture();
    let (reading, trials) = study(&spec).unwrap();
    assert_eq!(reading.rows.len(), 8);
    assert_eq!(reading.parent_dev_misses, 2);
    assert_eq!(reading.without_feedback_examples, 4);
    assert_eq!(reading.with_feedback_examples, 4);
    let mut agreement = 0;
    let mut conflict = 0;
    let mut overwritten = 0;
    for (p, row) in spec.held_out.iter().zip(&reading.rows) {
        let y = row.task_value;
        overwritten += usize::from(row.match_count > 1);
        if p.hint == y {
            agreement += 1;
        } else {
            conflict += 1;
        }
        assert_eq!(row.parent.intact.decision, p.hint);
        assert_eq!(row.without_feedback.intact.decision, p.hint);
        assert_eq!(row.with_feedback.intact.decision, y);
        for arms in [&row.parent, &row.without_feedback, &row.with_feedback] {
            assert_eq!(arms.mask_hint.decision, y);
            assert_eq!(arms.mask_kv.decision, p.hint);
        }
    }
    assert_eq!((agreement, conflict, overwritten), (4, 4, 4));
    let y = f64::from(reading.rows[spec.probe_index].task_value);
    assert_eq!(trials.len(), 9);
    assert_eq!(
        trials
            .iter()
            .map(|t| &t.question.target)
            .collect::<BTreeSet<_>>()
            .len(),
        9
    );
    assert_eq!(trials[0].truth, Answer::Value(-y));
    assert_eq!(trials[6].truth, Answer::Value(y));
    // These questions are about observed MODEL decisions, not a leaked task answer.
    assert_eq!(trials[0].question.hypotheses, trials[6].question.hypotheses);
    assert_ne!(
        trials[0].question.hypotheses[0].prediction,
        trials[0].question.hypotheses[1].prediction
    );
    assert!(trials.iter().all(|t| t
        .question
        .hypotheses
        .iter()
        .any(|h| h.prediction == t.truth)));
}

#[test]
fn dev_only_proposal_replays_and_binds_even_an_unselected_pool_row() {
    let mut case = fixture();
    let req = case.probe_request();
    let proposal = feedback::propose(&req).unwrap();
    assert_eq!(proposal.indices, vec![4, 5, 6, 7]);
    assert_eq!(proposal.work.parent_forwards, 4);
    assert_eq!(proposal.work.candidates_examined, 8);
    assert_eq!(proposal.observations.iter().filter(|r| r.missed).count(), 2);
    assert_eq!(proposal.authority, "proposal");
    assert!(feedback::violations(&proposal).is_empty());
    case.training.proposal_digest = Some(proposal.proposal_digest.clone());
    assert!(study(&case).is_ok());
    let mut changed = case.clone();
    // Edit a distractor only: the label, selection, work and both child states survive.
    // Only the binding of the complete ordered pool explains this rejection.
    let p = &mut changed.training.candidates[0];
    let distractor = p.keys.iter().position(|&k| k != p.query).unwrap();
    p.values[distractor] *= -1;
    assert!(study(&changed).is_err());
    changed.training.proposal_digest = None;
    assert!(study(&changed).is_ok());
    let mut forged = proposal.clone();
    forged.indices.swap(0, 1);
    assert!(!feedback::violations(&forged).is_empty());
    forged = proposal.clone();
    forged.request.provenance.push('!');
    assert!(!feedback::violations(&forged).is_empty());
    forged = proposal.clone();
    forged.observations[0].missed = !forged.observations[0].missed;
    assert!(!feedback::violations(&forged).is_empty());
    let mut other = req.clone();
    other.parent_weights[0] += 1.0;
    assert!(feedback::propose(&other).is_err()); // stale state ID
    let mut changed = req.clone();
    changed.candidates[0] = req.development[0].clone();
    assert!(feedback::propose(&changed).is_err()); // dev/candidate key leakage
    let mut leaked = serde_json::to_value(req).unwrap();
    leaked["held_out"] = serde_json::json!([]);
    assert!(serde_json::from_value::<feedback::ProbeRequest>(leaked).is_err());
}

#[test]
fn last_write_is_not_first_match_and_masking_is_before_the_readout() {
    let p = Prompt {
        keys: vec![3, 1, 3, 2],
        values: vec![-1, -1, 1, -1],
        query: 3,
        hint: -1,
    };
    let a = measure([2.0, 0.5], &p, 2.0).unwrap();
    assert_eq!(p.task_value().unwrap(), 1);
    assert_eq!(
        (a.intact.score, a.mask_hint.score, a.mask_kv.score),
        (1.0, 2.0, -1.0)
    );
    assert_eq!(measure([1.0, 0.5], &p, 2.0).unwrap().intact.decision, 0);
    assert!(measure([1.0, f64::MAX], &p, 2.0).is_err());
}

#[test]
fn physical_digest_ignores_provenance_and_probe_selection_but_binds_weights_and_inputs() {
    let spec = fixture();
    let digest = spec.condition_digest().unwrap();
    let mut reordered = spec.clone();
    reordered.held_out.reverse();
    reordered.probe_index = 0;
    reordered
        .training
        .provenance
        .push_str(" (new receipt label)");
    reordered.training.seed += 1;
    assert_eq!(digest, reordered.condition_digest().unwrap());
    let mut changed = spec.clone();
    changed.with_feedback.weights[1] += 0.125;
    assert_ne!(digest, changed.condition_digest().unwrap());
    let mut changed = spec.clone();
    changed.held_out[0].values[0] *= -1;
    assert_ne!(digest, changed.condition_digest().unwrap());
    let mut changed = spec.clone();
    changed.hint_scale *= 0.5;
    assert_ne!(digest, changed.condition_digest().unwrap());
}

#[test]
fn reject_forged_state_feedback_training_work_and_split_leakage() {
    let base = fixture();
    let mut bad = base.clone();
    bad.parent.weights[0] += 0.125;
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.with_feedback.parent_state_id = Some(base.initial.state_id.clone());
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.with_feedback = base.without_feedback.clone(); // valid ID, wrong update for its batch
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.training.parent_dev_scores[0] += 0.25;
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.training.with_feedback_indices = bad.training.without_feedback_indices.clone();
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.without_feedback.examples_seen += 1;
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.training.without_feedback_indices[0] = usize::MAX;
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.held_out[0] = base.training.development[0].clone();
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.held_out[0].values.pop();
    assert!(study(&bad).is_err());
    let mut bad = base.clone();
    bad.held_out[0].query = u32::MAX;
    assert!(study(&bad).is_err());
    let mut bad = base;
    bad.probe_index = bad.held_out.len();
    assert!(study(&bad).is_err());
}
