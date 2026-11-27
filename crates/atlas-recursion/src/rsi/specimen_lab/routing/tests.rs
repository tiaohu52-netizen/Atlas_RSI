use super::*;

fn switching_case() -> RoutingCase {
    serde_json::from_str(include_str!("example.json")).unwrap()
}

fn states(run: &RoutingRun) -> [f64; 3] {
    let [a, b] = &run.rounds;
    assert_eq!(a.output, b.input);
    [a.input, b.input, b.output]
}

fn binding(run: &RoutingRun) -> [(usize, u64, f64); 2] {
    let [a, b] = &run.rounds;
    [a, b].map(|r| (r.slot, r.version, r.weight))
}

fn assert_trial(trial: &Trial, target: &str, predictions: [(&str, f64); 2], truth: f64) {
    assert_eq!(trial.question.target, target);
    assert_eq!(trial.question.hypotheses.len(), predictions.len());
    for (h, (theory, estimate)) in trial.question.hypotheses.iter().zip(predictions) {
        assert_eq!(h.theory, theory);
        assert_eq!(h.prediction, Answer::Value(estimate));
    }
    assert_eq!(trial.truth, Answer::Value(truth));
}

#[test]
fn shared_slot_and_synchronized_copies_recover_the_same_edit_not_the_local_one() {
    let spec = switching_case();
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(binding(&r.parent_baseline), [(0, 1, 1.0), (0, 1, 1.0)]);
    assert_eq!(binding(&r.parent_edited), [(0, 2, 3.0), (0, 2, 3.0)]);
    assert_eq!(
        binding(&r.arms.unedited_natural),
        [(0, 1, 1.0), (1, 1, 1.0)]
    );
    assert_eq!(binding(&r.arms.edited_natural), [(0, 2, 3.0), (1, 1, 1.0)]);
    assert_eq!(binding(&r.synchronized_copies), [(0, 2, 3.0), (1, 2, 3.0)]);
    assert_eq!(states(&r.parent_baseline), [1.0, 2.0, 4.0]);
    assert_eq!(states(&r.parent_edited), [1.0, 4.0, 28.0]);
    assert_eq!(states(&r.synchronized_copies), states(&r.parent_edited));
    assert_eq!(r.physical_edit_delta, 24.0);
    assert_eq!(r.first_copy_delta, 16.0);
    assert_eq!(r.synchronized_delta, r.physical_edit_delta);
    assert_eq!(trials.len(), 2);
    assert_trial(
        &trials[0],
        "physical_edit_delta",
        [("local_only", 16.0), ("binding_transport", 24.0)],
        24.0,
    );
    assert_eq!(r.request, spec);
    let bytes = serde_json::to_vec(&r).unwrap();
    assert_eq!(serde_json::from_slice::<RoutingReading>(&bytes).unwrap(), r);
}

#[test]
fn four_arms_hold_the_expert_not_its_state_or_output() {
    let (r, trials) = study(&switching_case()).unwrap();
    let a = &r.arms;
    assert_eq!(states(&a.unedited_fixed), [1.0, 2.0, 4.0]);
    assert_eq!(states(&a.edited_fixed), [1.0, 4.0, 8.0]);
    assert_eq!(states(&a.unedited_natural), [1.0, 2.0, 4.0]);
    assert_eq!(states(&a.edited_natural), [1.0, 4.0, 20.0]);
    for run in [&a.unedited_fixed, &a.edited_fixed] {
        assert_eq!(run.fixed_second_expert, Some(0));
        assert_eq!(run.rounds[1].executed_expert, 0);
    }
    for run in [&a.unedited_natural, &a.edited_natural] {
        assert_eq!(run.fixed_second_expert, None);
        assert_eq!(run.rounds[1].executed_expert, run.rounds[1].natural_expert);
    }
    assert_eq!(a.edited_fixed.rounds[1].natural_expert, 1);
    assert_eq!(a.edited_natural.rounds[1].executed_expert, 1);
    assert_eq!(r.interaction.pair, "edit×natural");
    assert_eq!(r.interaction.arm_descriptors.len(), 4);
    assert_eq!(r.interaction.interaction, vec![12.0]); // 20 - 8 - 4 + 4
    assert_eq!(r.interaction.verdict, "non_additive");
    assert_trial(
        &trials[1],
        "reroute_contribution",
        [("additive", 0.0), ("gate_transport", 12.0)],
        12.0,
    );
}

#[test]
fn changing_only_input_can_leave_the_gate_fixed_without_erasing_binding_transport() {
    let spec = RoutingCase {
        input: 0.5,
        ..switching_case()
    };
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(states(&r.arms.unedited_natural), [0.5, 1.0, 2.0]);
    assert_eq!(states(&r.arms.edited_natural), [0.5, 2.0, 4.0]);
    assert_eq!(states(&r.arms.edited_fixed), [0.5, 2.0, 4.0]);
    assert_eq!(r.arms.edited_natural.rounds[1].executed_expert, 0);
    assert_eq!(r.arms.unedited_natural.rounds[1].executed_expert, 0);
    assert_eq!(states(&r.parent_edited), [0.5, 2.0, 8.0]);
    assert_eq!(r.synchronized_delta, 6.0);
    assert_eq!(r.interaction.interaction, vec![0.0]);
    assert_eq!(r.interaction.verdict, "additive");
    assert_trial(
        &trials[0],
        "physical_edit_delta",
        [("local_only", 2.0), ("binding_transport", 6.0)],
        6.0,
    );
    assert_trial(
        &trials[1],
        "reroute_contribution",
        [("additive", 0.0), ("gate_transport", 0.0)],
        0.0,
    );
}

#[test]
fn downward_switch_uses_the_high_baseline_clamp_and_signed_interaction() {
    let spec = RoutingCase {
        input: 2.0,
        weight_delta: -1.0,
        ..switching_case()
    };
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(r.arms.edited_fixed.fixed_second_expert, Some(1));
    assert_eq!(r.arms.edited_natural.rounds[1].executed_expert, 0);
    assert_eq!(states(&r.arms.unedited_natural), [2.0, 4.0, 20.0]);
    assert_eq!(states(&r.arms.edited_fixed), [2.0, 2.0, 10.0]);
    assert_eq!(states(&r.arms.edited_natural), [2.0, 2.0, 4.0]);
    assert_eq!(r.interaction.mean_abs_interaction, 6.0);
    assert_eq!(trials[1].truth, Answer::Value(-6.0));
    assert_trial(
        &trials[0],
        "physical_edit_delta",
        [("local_only", -16.0), ("binding_transport", -18.0)],
        -18.0,
    );
}

#[test]
fn a_gate_tie_selects_expert_one_but_a_switch_need_not_change_output() {
    let spec = RoutingCase {
        threshold: 4.0,
        expert_weights: [1.0, 1.0],
        ..switching_case()
    };
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(r.arms.edited_natural.rounds[1].input, spec.threshold);
    assert_eq!(r.arms.unedited_natural.rounds[1].executed_expert, 0);
    assert_eq!(r.arms.edited_natural.rounds[1].executed_expert, 1);
    assert_eq!(r.arms.edited_fixed.output(), r.arms.edited_natural.output());
    assert_eq!(trials[1].truth, Answer::Value(0.0));
}

#[test]
fn real_algebra_predictions_are_not_backfilled_from_rounded_observations() {
    // The edit is smaller than half an ulp of the parent. Both f64 forwards are
    // identical, but the factored real-algebra predictions survive publication.
    let spec = RoutingCase {
        shared_weight: 2.0_f64.powi(27),
        weight_delta: 2.0_f64.powi(-30),
        expert_weights: [0.0, 0.0],
        ..switching_case()
    };
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(r.parent_baseline.output(), r.parent_edited.output());
    assert_trial(
        &trials[0],
        "physical_edit_delta",
        [("local_only", 0.125), ("binding_transport", 0.25)],
        0.0,
    );

    // A route really switches, but adding expert weight 1 to 2^53 rounds away.
    // The separately measured four-arm residual must not be called a prior.
    let w = 2.0_f64.powi(53);
    let spec = RoutingCase {
        shared_weight: w,
        weight_delta: 2.0,
        threshold: w + 2.0,
        expert_weights: [0.0, 1.0],
        ..switching_case()
    };
    let (r, trials) = study(&spec).unwrap();
    assert_eq!(r.arms.edited_natural.rounds[1].executed_expert, 1);
    assert_eq!(r.arms.edited_fixed.rounds[1].executed_expert, 0);
    assert_trial(
        &trials[1],
        "reroute_contribution",
        [("additive", 0.0), ("gate_transport", w + 2.0)],
        0.0,
    );
}

#[test]
fn condition_key_ignores_labels_and_verdict_tolerance_not_the_physics() {
    let spec = switching_case();
    let key = spec.condition_digest().unwrap();
    let relabeled = RoutingCase {
        base_version: 9,
        edited_version: 17,
        tolerance: 12.0,
        ..spec.clone()
    };
    assert_eq!(relabeled.condition_digest().unwrap(), key);
    let (r, _) = study(&relabeled).unwrap();
    assert_eq!(r.interaction.subject, key);
    assert_eq!(r.interaction.interaction, vec![12.0]);
    assert_eq!(r.interaction.tolerance, 12.0);
    assert_eq!(r.interaction.verdict, "additive");
    assert_eq!(binding(&r.arms.edited_fixed), [(0, 17, 3.0), (1, 9, 1.0)]);
    for other in [
        RoutingCase {
            input: 0.5,
            ..spec.clone()
        },
        RoutingCase {
            shared_weight: 2.0,
            ..spec.clone()
        },
        RoutingCase {
            weight_delta: 0.0,
            ..spec.clone()
        },
        RoutingCase {
            expert_weights: [1.0, 5.0],
            ..spec.clone()
        },
        RoutingCase {
            threshold: 4.0,
            ..spec
        },
    ] {
        assert_ne!(other.condition_digest().unwrap(), key);
    }
}

#[test]
fn invalid_numbers_and_overflow_cannot_publish_nonfinite_truths() {
    for (spec, reason) in [
        (
            RoutingCase {
                expert_weights: [0.0, f64::NAN],
                ..switching_case()
            },
            "expert_weights[1]",
        ),
        (
            RoutingCase {
                threshold: f64::INFINITY,
                ..switching_case()
            },
            "threshold",
        ),
        (
            RoutingCase {
                tolerance: -1.0,
                ..switching_case()
            },
            "tolerance",
        ),
        (
            RoutingCase {
                shared_weight: 2.0_f64.powi(600),
                weight_delta: 0.0,
                expert_weights: [0.0; 2],
                ..switching_case()
            },
            "executed expert output",
        ),
    ] {
        assert!(study(&spec).unwrap_err().contains(reason));
    }
}
