use super::super::surface::{Answer, Hypothesis, Question, Trial};
use super::*;

mod blind;
mod budget;
mod feedback;
mod referee;

fn config() -> ArenaConfig {
    ArenaConfig {
        rounds: 2,
        candidates_per_round: 2,
        max_protocol_units_per_arm: 100_000,
        absolute_tolerance: 0.0,
        calibration_z: 1.96,
    }
}

fn task(id: &str, split: Split, target: &str, a: f64, b: f64, truth: f64) -> BoundTrial {
    BoundTrial {
        split,
        case_id: id.into(),
        instance_digest: hash(&id),
        cohort: match split {
            Split::Dev => "train-architecture",
            Split::Regression => "old",
            Split::Sealed => "unseen-architecture",
        }
        .into(),
        trial: Trial {
            question: Question {
                target: target.into(),
                hypotheses: vec![
                    Hypothesis {
                        theory: "z-prior".into(),
                        prediction: Answer::Value(a),
                    },
                    Hypothesis {
                        theory: "a-rival".into(),
                        prediction: Answer::Value(b),
                    },
                ],
            },
            truth: Answer::Value(truth),
        },
    }
}

fn panel() -> Vec<BoundTrial> {
    vec![
        task("d1", Split::Dev, "effect", 0., 4., 4.),
        task("unopened", Split::Dev, "quantity", 0., 9., 9.),
        task("d2-default", Split::Dev, "quantity", 10., 20., 10.),
        task("d2-challenge", Split::Dev, "effect", -1., 7., 7.),
        task("r", Split::Regression, "stable", 50., 40., 50.),
        task("s", Split::Sealed, "effect", -3., 12., 12.),
    ]
}

fn arm(report: &ArenaReport, who: Arm) -> &ArmReport {
    report.arms.iter().find(|a| a.arm == who).unwrap()
}

fn final_comparison(a: &ArmReport) -> &Comparison {
    &a.versus_history[0].comparison
}
