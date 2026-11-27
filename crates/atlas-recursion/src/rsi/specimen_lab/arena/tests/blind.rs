use super::*;

#[test]
fn held_out_truth_reversal_cannot_change_even_one_precommitted_choice() {
    let mut tasks = panel();
    let before = run_arena(&config(), &tasks).unwrap();
    tasks[4].trial.truth = Answer::Value(40.);
    tasks[5].trial.truth = Answer::Value(-3.);
    let after = run_arena(&config(), &tasks).unwrap();
    assert_eq!(before.tournament_commitment, after.tournament_commitment);
    assert_eq!(before.calibration, after.calibration);
    for (a, b) in before.arms.iter().zip(&after.arms) {
        assert_eq!(a.dev, b.dev);
        assert_eq!(a.history, b.history);
        assert_eq!(a.costs, b.costs);
        for (x, y) in a.final_openings.iter().zip(&b.final_openings) {
            for (i, j) in x.by_epoch.iter().zip(&y.by_epoch) {
                assert_eq!(i.submission, j.submission);
            }
        }
        assert!(!final_comparison(b).supports_proposal);
    }
    let p = final_comparison(arm(&after, Arm::Both));
    assert_eq!(p.sealed.lost, 1);
    assert_eq!(p.old_capability, OldCapability::NoPositiveBaseline);
}

#[test]
fn unopened_dev_truth_is_neither_prescored_nor_used_by_any_arm() {
    let mut tasks = panel();
    let before = run_arena(&config(), &tasks).unwrap();
    // None of the four constructors selected index 1. Even validating/serializing its private
    // reference would cross the protocol boundary. It must not become a vote or digest input.
    tasks[1].trial.truth = Answer::Value(f64::NAN);
    assert_eq!(before, run_arena(&config(), &tasks).unwrap());
}

#[test]
fn renaming_keys_does_not_break_the_declared_prior_or_learned_votes() {
    let mut tasks = panel();
    let original = run_arena(&config(), &tasks).unwrap();
    for t in &mut tasks {
        t.case_id.push_str("-new");
        t.cohort.push_str("-renamed");
        t.trial.question.target = format!("opaque-{}", t.trial.question.target);
        // Swap the lexical order without changing the order on the visible surface.
        t.trial.question.hypotheses[0].theory = "aardvark".into();
        t.trial.question.hypotheses[1].theory = "zulu".into();
    }
    let renamed = run_arena(&config(), &tasks).unwrap();
    for (a, b) in original.arms.iter().zip(&renamed.arms) {
        assert_eq!(a.dev[1].opening.task, b.dev[1].opening.task);
        for (x, y) in a.final_openings.iter().zip(&b.final_openings) {
            for (i, j) in x.by_epoch.iter().zip(&y.by_epoch) {
                assert_eq!(i.submission.selection.answer, j.submission.selection.answer);
                assert_eq!(i.correct, j.correct);
            }
        }
        assert_eq!(
            b.dev[0].opening.by_epoch[0]
                .submission
                .selection
                .theory
                .as_deref(),
            Some("aardvark")
        );
    }
    assert_eq!(
        arm(&renamed, Arm::Both).final_openings[1].by_epoch[2]
            .submission
            .selection
            .theory
            .as_deref(),
        Some("zulu")
    );
}

#[test]
fn relabelled_instances_and_ambiguous_theories_are_not_new_evidence() {
    let mut tasks = panel();
    tasks[5].instance_digest = tasks[0].instance_digest.clone();
    assert!(run_arena(&config(), &tasks)
        .unwrap_err()
        .contains("instance"));
    let mut tasks = panel();
    tasks[5].trial.question.hypotheses[1].theory = "z-prior".into();
    assert!(run_arena(&config(), &tasks)
        .unwrap_err()
        .contains("duplicate theory"));
}
