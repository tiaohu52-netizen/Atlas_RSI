use super::*;

#[test]
fn matched_caps_charge_every_candidate_every_version_and_every_opening() {
    let mut cfg = config();
    let mut tasks = panel();
    // Three extra prepaid predictions are never selected. Two are even outside the schedule.
    tasks[1].trial.question.hypotheses.push(Hypothesis {
        theory: "loser".into(),
        prediction: Answer::Abstain,
    });
    tasks.push(task("surplus", Split::Dev, "unused", 1., 2., 2.));
    let run = run_arena(&cfg, &tasks).unwrap();
    for a in &run.arms {
        let c = &a.costs;
        assert_eq!(
            (
                c.supplied_tasks,
                c.supplied_references,
                c.supplied_predictions
            ),
            (7, 7, 15)
        );
        assert_eq!((c.challenge_previews, c.challenge_selections), (4, 2));
        // 1 + 2 historical versions on selected dev; 3 on each of 2 final tasks. Two theories per ranking.
        assert_eq!((c.theory_previews, c.answer_selections), (18, 9));
        assert_eq!(
            (
                c.truth_reveals,
                c.answer_judgments,
                c.dev_alternative_judgments
            ),
            (4, 9, 4)
        );
        assert_eq!(c.proposal_judgments, 2);
        assert_eq!(
            c.instrument_vote_updates,
            if matches!(a.arm, Arm::InstrumentOnly | Arm::Both) {
                4
            } else {
                0
            }
        );
        assert_eq!(
            c.constructor_updates,
            if matches!(a.arm, Arm::ConstructorOnly | Arm::Both) {
                2
            } else {
                0
            }
        );
        assert_eq!(Some(a.total_protocol_units), c.total());
    }
    assert_eq!(run.shared_contrast_judgments, 6);
    assert_eq!(run.calibration.control_reveals, 13);
    assert_eq!(run.calibration.answer_judgments, 26);
    cfg.max_protocol_units_per_arm = run
        .arms
        .iter()
        .map(|a| a.total_protocol_units)
        .max()
        .unwrap();
    assert!(run_arena(&cfg, &tasks).is_ok());
    cfg.max_protocol_units_per_arm -= 1;
    assert!(run_arena(&cfg, &tasks).unwrap_err().contains("budget"));
}

#[test]
fn replay_is_exact_and_undersized_menus_do_not_borrow_a_final_task() {
    let mut cfg = config();
    let tasks = panel();
    let run = run_arena(&cfg, &tasks).unwrap();
    let saved: ArenaReport = serde_json::from_slice(&serde_json::to_vec(&run).unwrap()).unwrap();
    assert_eq!(saved, run_arena(&cfg, &tasks).unwrap());
    cfg.rounds = 3;
    assert!(run_arena(&cfg, &tasks).unwrap_err().contains("dev offers"));
    cfg.candidates_per_round = 0;
    assert!(run_arena(&cfg, &tasks).is_err());
}
