use super::*;
use crate::rsi::specimen_lab::Specimen;
use serde_json::json;

fn case(spectrum: &[f64], rule: MedianRule, programs: &[&str]) -> MedianCase {
    MedianCase {
        spectrum: spectrum.to_vec(),
        median_rule: rule,
        rotation: None,
        programs: programs.iter().map(|s| (*s).into()).collect(),
    }
}

fn only(trials: &[Trial]) -> &Trial {
    let [trial] = trials else {
        panic!("one named task expected: {trials:?}")
    };
    trial
}

fn near(answer: Answer, expected: f64) {
    let Answer::Value(actual) = answer else {
        panic!("expected {expected}, got {answer:?}")
    };
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

#[test]
fn gold_separates_the_spectral_mean_and_both_middle_ranks() {
    // This is a specimen as accepted by Sample, not a separate fixture wire format.
    let input = json!({"family":"median","parameters":{
        "spectrum":[1,2,6,20], "median_rule":"median_mean",
        "programs":["mean_abs","top_eigen","spectral_mean","median_lower","median_upper",
                    "median_mean","spectrum|estimator_median"]
    }});
    let Specimen::Median(spec) = serde_json::from_value(input).unwrap() else {
        panic!("wrong family")
    };
    let (reading, trials) = study(&spec).unwrap();
    let trial = only(&trials);
    assert_eq!(trial.truth, Answer::Value(4.0));
    assert_eq!(trial.question.target, "median_eigen/median_mean");
    // In this construction every diagonal entry is 7.25, not the median 4.
    assert_eq!(reading.matrix.data[0], 7.25);
    assert_eq!(reading.matrix.data[1], 5.75);
    assert!(reading.spectrum_error.is_none());
    let spectrum = reading.measured_spectrum.as_ref().unwrap();
    assert_eq!(spectrum.len(), 4);
    for (&v, expected) in spectrum.iter().zip([1.0, 2.0, 6.0, 20.0]) {
        near(Answer::Value(v), expected);
    }
    let expected = [5.0, 20.0, 7.25, 2.0, 6.0, 4.0, 4.0];
    assert_eq!(trial.question.hypotheses.len(), expected.len());
    for ((h, name), value) in trial
        .question
        .hypotheses
        .iter()
        .zip(&spec.programs)
        .zip(expected)
    {
        assert_eq!(&h.theory, name);
        near(h.prediction, value);
    }
    for (old, value) in [("mean_abs", 5.0), ("top_eigen", 20.0)] {
        let old_only = MedianCase {
            programs: vec![old.into()],
            ..spec.clone()
        };
        let (_, trials) = study(&old_only).unwrap();
        let [submitted] = only(&trials).question.hypotheses.as_slice() else {
            panic!("old champion gained another program")
        };
        near(submitted.prediction, value); // no implicit correct alternative
        assert_eq!(only(&trials).truth, Answer::Value(4.0));
    }
}

#[test]
fn changing_only_the_rule_does_not_change_any_program_answer() {
    let mut spec = case(
        &[3.0, -12.0, 9.0, -4.0],
        MedianRule::MedianLower,
        &[
            "spectral_mean",
            "median_lower",
            "median_mean",
            "median_upper",
        ],
    );
    spec.rotation = Some(vec![
        vec![0.6, -0.8, 0.0, 0.0],
        vec![0.8, 0.6, 0.0, 0.0],
        vec![0.0, 0.0, 0.8, 0.6],
        vec![0.0, 0.0, -0.6, 0.8],
    ]);
    let (original, original_trials) = study(&spec).unwrap();
    // First plane: A[0,1] = 0.6 * 0.8 * (3 - (-12)); catches transposing Q or sorting it away.
    near(Answer::Value(original.matrix.data[1]), 7.2);
    for (rule, target, expected) in [
        (MedianRule::MedianLower, "median_eigen/median_lower", -4.0),
        (MedianRule::MedianMean, "median_eigen/median_mean", -0.5),
        (MedianRule::MedianUpper, "median_eigen/median_upper", 3.0),
    ] {
        spec.median_rule = rule;
        let (reading, trials) = study(&spec).unwrap();
        let t = only(&trials);
        assert_eq!(reading, original);
        assert_eq!(
            t.question.hypotheses,
            only(&original_trials).question.hypotheses
        );
        assert_eq!(t.question.target, target);
        assert_eq!(t.truth, Answer::Value(expected));
        near(
            t.question
                .hypotheses
                .iter()
                .find(|h| h.theory == rule.name())
                .unwrap()
                .prediction,
            expected,
        );
    }
    near(original.spectral_mean, -1.0);
}

#[test]
fn split_identity_binds_the_matrix_not_an_equivalent_recipe_or_theory_pool() {
    let mut spec = case(&[-1.0, 3.0], MedianRule::MedianMean, &["mean_abs"]);
    let physical = spec.condition_digest().unwrap();
    spec.programs = vec!["spectrum|estimator_median".into()];
    spec.median_rule = MedianRule::MedianLower;
    // Explicit negative of the default Q: identical QΛQᵀ.
    spec.rotation = Some(vec![vec![-0.6, 0.8], vec![-0.8, -0.6]]);
    assert_eq!(spec.condition_digest().unwrap(), physical);
    spec.rotation = Some(vec![vec![0.8, -0.6], vec![0.6, 0.8]]);
    assert_ne!(spec.condition_digest().unwrap(), physical); // same spectrum, different matrix
}

#[test]
fn missing_programs_abstain_without_erasing_an_identifiable_truth() {
    let mut spec = case(
        &[2.0, -9.0, 1.0],
        MedianRule::MedianUpper,
        &[
            "nonexistent_formula",
            "spectrum",
            "spectrum|estimator_median",
        ],
    );
    let (_, trials) = study(&spec).unwrap();
    let t = only(&trials);
    assert_eq!(t.truth, Answer::Value(1.0));
    assert_eq!(t.question.hypotheses[0].prediction, Answer::Abstain);
    assert_eq!(t.question.hypotheses[1].prediction, Answer::Abstain); // vector is not an answer
    near(t.question.hypotheses[2].prediction, 1.0);
    spec.programs.clear();
    let (_, trials) = study(&spec).unwrap();
    assert!(only(&trials).question.hypotheses.is_empty());
}

#[test]
fn arena_learns_the_program_not_the_development_answer() {
    use crate::rsi::specimen_lab::{
        arena,
        surface::{BoundTrial, Split},
    };

    // The incumbent is deliberately first. Only dev feedback can move the actual RSI
    // chain ahead of it; the sealed truth (-2.5) is not the dev answer (4).
    let solver = "spectrum|estimator_median";
    let bind = |id: &str, split, spectrum: &[f64]| {
        let spec = case(
            spectrum,
            MedianRule::MedianMean,
            &["mean_abs", "top_eigen", solver],
        );
        let (_, trials) = study(&spec).unwrap();
        BoundTrial {
            split,
            cohort: "spectrum".into(),
            case_id: id.into(),
            instance_digest: spec.condition_digest().unwrap(),
            trial: only(&trials).clone(),
        }
    };
    let tasks = [
        bind("dev", Split::Dev, &[1., 2., 6., 20.]),
        bind("old", Split::Regression, &[-1., 49.]), // mean_abs and the correct chain both hit 24
        bind("new", Split::Sealed, &[-9., -4., -1., 16.]),
    ];
    let config = serde_json::from_value(json!({"rounds":1,"candidates_per_round":1,
        "max_protocol_units_per_arm":10000,"absolute_tolerance":1e-8,"calibration_z":1.96}))
    .unwrap();
    let report = arena::run_arena(&config, &tasks).unwrap();
    let arm = report
        .arms
        .iter()
        .find(|a| a.arm == arena::Arm::InstrumentOnly)
        .unwrap();
    assert!(!arm.dev[0].theory_hits["mean_abs"]);
    assert!(!arm.dev[0].theory_hits["top_eigen"]);
    assert!(arm.dev[0].theory_hits[solver]);
    let sealed = arm.final_openings.iter().find(|o| o.task == 2).unwrap();
    let [old, learned] = sealed.by_epoch.as_slice() else {
        panic!("expected two committed policies")
    };
    assert_eq!(old.submission.selection.theory.as_deref(), Some("mean_abs"));
    assert!(!old.correct);
    assert_eq!(learned.submission.selection.theory.as_deref(), Some(solver));
    near(learned.submission.selection.answer, -2.5);
    assert!(learned.correct);
    assert_eq!(arm.versus_history[0].comparison.regression.both_hit, 1);
}

#[test]
fn invalid_constructions_and_ambiguous_program_ids_do_not_silently_fall_back() {
    for values in [vec![], vec![1.0], vec![0.0, 0.0], vec![1.0, f64::NAN]] {
        assert!(study(&case(&values, MedianRule::MedianMean, &[])).is_err());
    }
    let mut spec = case(&[-1.0, 3.0], MedianRule::MedianMean, &[]);
    for q in [
        vec![vec![1.0, 0.0]],
        vec![vec![1.0, 0.0], vec![0.5, 1.0]],
        vec![vec![0.0, 1.0], vec![1.0, 0.0]],
    ] {
        spec.rotation = Some(q);
        assert!(study(&spec).is_err());
    }
    spec.rotation = None;
    spec.programs = vec!["top_eigen".into(), "top_eigen".into()];
    assert!(study(&spec).is_err());
    assert!(serde_json::from_value::<MedianCase>(json!({"spectrum":[1,2]})).is_err());
    assert!(
        serde_json::from_value::<MedianCase>(json!({"spectrum":[1,2],"median_rule":"median"}))
            .is_err()
    );
}
