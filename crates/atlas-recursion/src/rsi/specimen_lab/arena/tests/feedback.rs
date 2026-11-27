use super::*;

#[test]
fn dev_receipts_change_both_real_decisions_and_preserve_the_old_champion() {
    let tasks = panel();
    let report = run_arena(&config(), &tasks).unwrap();
    assert_eq!(report.arms.len(), 4);
    for arm in &report.arms {
        let [v0, v1, v2] = &arm.history[..] else {
            panic!("wrong history length")
        };
        let [first, second] = &arm.dev[..] else {
            panic!("wrong dev length")
        };
        let ctor = matches!(arm.arm, Arm::Both | Arm::ConstructorOnly);
        let inst = matches!(arm.arm, Arm::Both | Arm::InstrumentOnly);
        assert_eq!(
            (&v0.ids, &v1.ids, &v1.ids, &v2.ids),
            (&first.parent, &first.child, &second.parent, &second.child)
        );
        assert_eq!(first.opening.task, 0);
        assert!(first.solvable_counterexample);
        assert_eq!(second.opening.task, if ctor { 3 } else { 2 });
        assert_eq!(
            second.constructor_matched_dev_receipt.as_ref(),
            ctor.then_some(&first.dev_receipt)
        );
        assert_eq!(v0.ids.constructor != v1.ids.constructor, ctor);
        assert_eq!(v0.ids.instrument != v1.ids.instrument, inst);
        let row = &arm.final_openings[1];
        let [old, middle, current] = &row.by_epoch[..] else {
            panic!("missing historical opponent")
        };
        assert_eq!(old.submission.selection.theory.as_deref(), Some("z-prior"));
        assert!(old.submission.selection.matched_dev_receipt.is_none());
        assert!(!old.correct);
        assert_eq!(middle.correct, inst);
        assert_eq!(current.correct, inst);
        assert_eq!(
            current.submission.selection.answer,
            Answer::Value(if inst { 12. } else { -3. })
        );
        assert_eq!(final_comparison(arm).supports_proposal, inst);
    }
    let both = arm(&report, Arm::Both);
    let second = &both.dev[1].opening.by_epoch;
    assert!(!second[0].correct && second[1].correct); // same *new dev task*, opposite answers
    assert_eq!(
        second[1].submission.selection.matched_dev_receipt.as_ref(),
        Some(&both.dev[0].dev_receipt)
    );
    assert_eq!(second[1].submission.selection.answer, Answer::Value(7.)); // not the cached dev answer 4
    assert_eq!(both.versus_history[1].comparison.sealed.both_hit, 1);
    assert!(!both.versus_history[1].comparison.supports_proposal);
    // Both is not superior to instrument-only here. A second counter does not imply synergy.
    let cross = report
        .contrasts
        .iter()
        .find(|p| p.reference_arm == Arm::InstrumentOnly && p.candidate_arm == Arm::Both)
        .unwrap();
    assert!(!cross.comparison.judge_accepts);
    assert_eq!(report.contrasts.len(), 6);
}

#[test]
fn reversing_dev_reference_changes_the_following_challenge_prediction_and_champion() {
    let mut tasks = panel();
    let original = run_arena(&config(), &tasks).unwrap();
    tasks[0].trial.truth = Answer::Value(0.);
    let reversed = run_arena(&config(), &tasks).unwrap();
    let (a, b) = (arm(&original, Arm::Both), arm(&reversed, Arm::Both));
    assert_eq!(
        a.dev[0].opening.by_epoch[0].submission,
        b.dev[0].opening.by_epoch[0].submission
    );
    assert!(!b.dev[0].solvable_counterexample);
    assert_ne!(a.dev[0].dev_receipt, b.dev[0].dev_receipt);
    assert_ne!(a.history[1].ids, b.history[1].ids);
    assert_eq!((a.dev[1].opening.task, b.dev[1].opening.task), (3, 2));
    assert_ne!(
        a.final_openings[1].by_epoch[2].correct,
        b.final_openings[1].by_epoch[2].correct
    );
    assert!(!final_comparison(b).supports_proposal);
    assert_eq!(
        arm(&original, Arm::Frozen).history,
        arm(&reversed, Arm::Frozen).history
    );
}

#[test]
fn history_is_not_cherry_picked_after_a_later_champion_loses() {
    let mut tasks = panel();
    tasks[3].trial.truth = Answer::Value(-1.); // cancels the first vote; declared prior wins the tie
    let report = run_arena(&config(), &tasks).unwrap();
    let a = arm(&report, Arm::Both);
    let sealed = &a.final_openings[1].by_epoch;
    assert_eq!(
        sealed.iter().map(|s| s.correct).collect::<Vec<_>>(),
        [false, true, false]
    );
    assert_eq!(a.versus_history[1].comparison.sealed.lost, 1);
    assert!(!a
        .versus_history
        .iter()
        .any(|c| c.comparison.supports_proposal));
}
