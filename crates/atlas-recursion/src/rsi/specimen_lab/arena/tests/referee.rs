use super::*;

#[test]
fn independently_labelled_controls_expose_always_reject_and_always_accept() {
    let tasks = panel();
    let cfg = config();
    let real = run_arena(&cfg, &tasks).unwrap();
    let real_cal = &real.calibration;
    assert!(real_cal.passed_controls);
    assert!(atlas_foundry::calibration_violations(&real_cal.result).is_empty());
    assert_eq!(
        (
            real_cal.result.false_accept.n,
            real_cal.result.false_reject.n
        ),
        (4, 2)
    );
    assert!(real_cal.result.false_accept.ci_high > 0. && real_cal.result.false_reject.ci_high > 0.);
    for forced in [false, true] {
        let judge = Judge {
            rule: if forced { "accept-all" } else { "reject-all" },
            tolerance: cfg.absolute_tolerance,
            decision: if forced { |_, _| true } else { |_, _| false },
        };
        let run = run_with_judge(&cfg, &tasks, &judge).unwrap();
        let cal = &run.calibration;
        assert_eq!(cal.controls, real_cal.controls);
        assert_eq!(
            cal.result.sealed_set_digest,
            real_cal.result.sealed_set_digest
        );
        assert_ne!(cal.result.code_version, real_cal.result.code_version);
        assert!(!cal.passed_controls);
        let rate = if forced {
            &cal.result.false_accept
        } else {
            &cal.result.false_reject
        };
        assert!(rate.n > 0);
        assert_eq!(rate.successes, rate.n);
        let both = final_comparison(arm(&run, Arm::Both));
        assert_eq!(both.judge_accepts, forced);
        assert!(!both.supports_proposal);
        assert!(run
            .contrasts
            .iter()
            .all(|p| !p.comparison.supports_proposal));
    }
}

#[test]
fn final_gain_alone_cannot_cover_zero_missing_or_traded_away_old_hits() {
    let cfg = config();
    let mut tasks = panel();
    tasks[4].trial.truth = Answer::Value(99.);
    let run = run_arena(&cfg, &tasks).unwrap();
    let c = final_comparison(arm(&run, Arm::Both));
    assert_eq!(c.sealed.gained, 1);
    assert_eq!(c.old_capability, OldCapability::NoPositiveBaseline);
    assert!(!c.supports_proposal);
    tasks.remove(4);
    let missing = run_arena(&cfg, &tasks).unwrap();
    let c = final_comparison(arm(&missing, Arm::Both));
    assert_eq!(c.regression, PairedScore::default());
    assert_eq!(c.old_capability, OldCapability::NoRegressionTasks);
    assert!(!c.supports_proposal);
    tasks.extend([
        task("old-hit", Split::Regression, "effect", 1., 2., 1.),
        task("replacement", Split::Regression, "effect", 1., 2., 2.),
    ]);
    let swapped = run_arena(&cfg, &tasks).unwrap();
    let c = final_comparison(arm(&swapped, Arm::Both));
    assert_eq!((c.regression.gained, c.regression.lost), (1, 1));
    assert_eq!(c.old_capability, OldCapability::LostOldHits);
    assert!(!c.judge_accepts);
}

#[test]
fn abstention_is_not_nonidentifiability_and_a_hit_in_the_list_is_not_a_correct_submission() {
    let mut tasks = panel();
    tasks[5].trial.question.hypotheses[1].prediction = Answer::Unidentifiable;
    tasks[5].trial.truth = Answer::Unidentifiable;
    let run = run_arena(&config(), &tasks).unwrap();
    let rows = &arm(&run, Arm::Both).final_openings[1].by_epoch;
    assert!(!rows[0].correct && rows[2].correct);
    tasks[5].trial.question.hypotheses.clear();
    let abstained = run_arena(&config(), &tasks).unwrap();
    for a in &abstained.arms {
        for s in &a.final_openings[1].by_epoch {
            assert_eq!(s.submission.selection.theory, None);
            assert_eq!(s.submission.selection.answer, Answer::Abstain);
            assert!(!s.correct);
        }
        assert!(!final_comparison(a).supports_proposal);
    }
    tasks[5].trial.truth = Answer::Abstain;
    assert!(run_arena(&config(), &tasks).is_err());
}
