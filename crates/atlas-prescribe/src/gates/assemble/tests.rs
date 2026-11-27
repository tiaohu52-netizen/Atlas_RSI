use super::*;
use crate::plan::{
    CandidateStatus, Confidence, HeadroomEstimate, NullBand, Reachability, SelectionGain,
    TaxEstimate,
};
use std::collections::BTreeMap;

fn cand(name: &str, effect: f64, reach: f64) -> Candidate {
    Candidate {
        method: name.to_string(),
        operator: "test".to_string(),
        budget: serde_json::json!({}),
        status: CandidateStatus::Eligible,
        reachability: Reachability {
            task_region: reach,
            interval: [reach, reach],
            by_rung: BTreeMap::new(),
            basis: "test".to_string(),
            gaps: BTreeMap::new(),
        },
        tax: TaxEstimate {
            value: 0.0,
            interval: [0.0, 0.0],
            approx: "test".to_string(),
            note: String::new(),
        },
        headroom: HeadroomEstimate {
            value: effect,
            interval: [effect, effect],
            basis: "test".to_string(),
        },
        profile: build_profile_test(),
        null: NullBand {
            family: "test".to_string(),
            seeds: 0,
            q05: 0.0,
            q50: 0.0,
            q95: 0.0,
            band_width: 0.0,
            sources: Vec::new(),
        },
        selection_gain: SelectionGain {
            value: effect,
            interval: [effect, effect],
            effect,
            identifiable: true,
            note: String::new(),
        },
        hyperparameters: BTreeMap::new(),
        stop: crate::plan::StopRules {
            kappa_flip: false,
            rung_guard: Vec::new(),
            reachability_floor: reach,
            status: "test".to_string(),
        },
        confidence: Confidence::Identifiable,
        risks: Vec::new(),
    }
}

fn build_profile_test() -> crate::plan::ProfileEstimate {
    crate::plan::ProfileEstimate {
        rungs: BTreeMap::new(),
        measured: Vec::new(),
        unmeasured: Vec::new(),
        target: Vec::new(),
        alignment: None,
        basis: "test".to_string(),
    }
}

#[test]
fn one_axis_winner_dominates() {
    let a = cand("a", 0.05, 1.0);
    let b = cand("b", 0.02, 0.7);
    assert_eq!(pareto_front(&[&a, &b]).len(), 1);
}

#[test]
fn tradeoff_is_pareto() {
    let a = cand("a", 0.05, 0.7);
    let b = cand("b", 0.02, 1.0);
    let front = pareto_front(&[&a, &b]);
    assert_eq!(front.len(), 2);
}
