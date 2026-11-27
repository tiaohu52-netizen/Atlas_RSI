//! Independent, pre-labelled synthetic controls. None are mined from a successful policy,
//! the dev pool, or a final task. Keep failures, including the miss rate of a reject-all judge.

use atlas_foundry::{
    calibrate_judge, CalibrationCase, CalibrationRequest, JudgeCalibration, CASE_SHOULD_ACCEPT,
    CASE_SHOULD_REJECT, VERDICT_ACCEPTED, VERDICT_REJECTED,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::super::surface::Answer;
use super::hash;
use super::judge::{Judge, PairedScore};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ControlPair {
    pub old: Answer,
    pub new: Answer,
    pub truth: Answer,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct JudgeControl {
    pub id: String,
    pub should_accept: bool,
    pub sealed: Vec<ControlPair>,
    pub regression: Vec<ControlPair>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationAudit {
    pub controls: Vec<JudgeControl>,
    pub result: JudgeCalibration,
    /// Passing the planted examples is not a population error bound (see the Wilson CIs).
    pub passed_controls: bool,
    /// Shared one-time control costs, not charged four times as policy work.
    pub control_reveals: usize,
    pub answer_judgments: usize,
    pub proposal_judgments: usize,
}

fn controls() -> Vec<JudgeControl> {
    use Answer::{Abstain, Unidentifiable, Value};
    let pair = |old, new, truth| ControlPair { old, new, truth };
    // The labels are specified *before* running the tested judge; no accept-until-good loop.
    let gain = pair(Abstain, Value(7.0), Value(7.0));
    let retained = pair(Unidentifiable, Unidentifiable, Unidentifiable);
    let lost = pair(Unidentifiable, Abstain, Unidentifiable);
    let missed = pair(Abstain, Value(0.0), Unidentifiable);
    let case = |id: &str, should_accept, sealed, regression| JudgeControl {
        id: id.to_owned(),
        should_accept,
        sealed,
        regression,
    };
    vec![
        case(
            "new-numeric-hit",
            true,
            vec![gain.clone()],
            vec![retained.clone()],
        ),
        case(
            "recover-nonidentifiability",
            true,
            vec![pair(Value(1.0), Unidentifiable, Unidentifiable)],
            vec![retained.clone()],
        ),
        case(
            "no-final-gain",
            false,
            vec![retained.clone()],
            vec![retained.clone()],
        ),
        case(
            "wrong-number",
            false,
            vec![pair(Abstain, Value(-f64::MAX), Value(f64::MAX))],
            vec![retained],
        ),
        case(
            "lost-old-hit-despite-replacement",
            false,
            vec![gain.clone()],
            vec![lost, gain.clone()],
        ),
        case("zero-old-baseline", false, vec![gain], vec![missed]),
    ]
}

fn score(judge: &Judge, pairs: &[ControlPair]) -> PairedScore {
    let mut score = PairedScore::default();
    for pair in pairs {
        score.record(
            judge.correct(&pair.old, &pair.truth),
            judge.correct(&pair.new, &pair.truth),
        );
    }
    score
}

pub(super) fn calibrate(judge: &Judge, z: f64) -> Result<CalibrationAudit, String> {
    let controls = controls();
    let cases = controls
        .iter()
        .map(|c| {
            let accepted = (judge.decision)(&score(judge, &c.sealed), &score(judge, &c.regression));
            CalibrationCase {
                case_id: c.id.clone(),
                kind: if c.should_accept {
                    CASE_SHOULD_ACCEPT
                } else {
                    CASE_SHOULD_REJECT
                }
                .into(),
                judge_verdict: if accepted {
                    VERDICT_ACCEPTED
                } else {
                    VERDICT_REJECTED
                }
                .into(),
                rule_family: "paired-strict-gain-and-retain-every-old-hit".into(),
                evidence: hash(c),
            }
        })
        .collect();
    let result = calibrate_judge(&CalibrationRequest {
        code_version: hash(&(
            include_str!("judge.rs").replace("\r\n", "\n"),
            judge.rule,
            judge.tolerance,
        )),
        z,
        sealed_set_digest: hash(&controls),
        generator: "specimen_lab/arena".into(),
        generator_version: "prelabelled-pairs/1".into(),
        cases,
    })
    .map_err(|e| e.reason().to_owned())?;
    let passed_controls = [&result.false_accept, &result.false_reject]
        .into_iter()
        .all(|rate| rate.n != 0 && rate.successes == 0);
    let control_reveals = controls
        .iter()
        .map(|c| c.sealed.len() + c.regression.len())
        .sum();
    Ok(CalibrationAudit {
        proposal_judgments: controls.len(),
        controls,
        result,
        passed_controls,
        control_reveals,
        answer_judgments: 2 * control_reveals,
    })
}
