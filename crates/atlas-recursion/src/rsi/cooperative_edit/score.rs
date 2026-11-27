use super::decision::{DecisionCase, DecisionRequest, Trial};
use super::formula;
use atlas_core::cooperative_edit::CaseRole;
use atlas_formula::Value;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Empirical score and evidence for each retention condition on one candidate.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct CandidateScore {
    /// Candidate identity from the input.
    pub id: String,
    /// Measured combination of regions.
    pub regions: Vec<String>,
    /// Trial step size.
    pub scale: f64,
    /// True when the arm passed every gain and retention check.
    pub eligible: bool,
    /// Weighted mean baseline loss minus trial loss on goal cases.
    pub gain: f64,
    /// Weighted mean trial loss minus baseline loss across the entire declared split.
    pub global_regression: f64,
    /// Weighted loss increase within each named group.
    pub group_regressions: BTreeMap<String, f64>,
    /// Group witnessing the largest increase.
    pub worst_group: String,
    /// Largest signed group mean loss increase.
    pub worst_group_regression: f64,
    /// Signed trial loss minus baseline loss for each observation.
    pub case_regressions: BTreeMap<String, f64>,
    /// Retention observation witnessing the largest loss increase.
    pub worst_retained_case: String,
    /// Largest signed loss increase on a retention case.
    pub worst_retention: f64,
    /// Every gate failed by this program.
    pub reasons: Vec<String>,
}

pub(super) struct Panels<'a> {
    cases: &'a [DecisionCase],
    all: Vec<usize>,
    goal: Vec<usize>,
    retain: Vec<usize>,
    groups: BTreeMap<&'a str, Vec<usize>>,
}

fn exceeds(observed: f64, limit: f64, band: f64) -> bool {
    observed > limit && observed - limit > band
}

impl<'a> Panels<'a> {
    pub(super) fn new(cases: &'a [DecisionCase]) -> Self {
        let mut panels = Self {
            cases,
            all: (0..cases.len()).collect(),
            goal: vec![],
            retain: vec![],
            groups: BTreeMap::new(),
        };
        for (i, c) in cases.iter().enumerate() {
            match c.role {
                CaseRole::Goal => panels.goal.push(i),
                CaseRole::Retain => panels.retain.push(i),
            }
            panels.groups.entry(&c.group).or_default().push(i);
        }
        panels
    }
    fn mean(&self, changes: &[f64], indices: &[usize]) -> Result<f64, String> {
        let values = Value::Vector(indices.iter().map(|&i| changes[i]).collect());
        let weights = Value::Vector(indices.iter().map(|&i| self.cases[i].weight).collect());
        match formula("weighted_observation_mean", &[values, weights])? {
            Value::Scalar(value) if value.is_finite() => Ok(value),
            _ => Err("weighted panel mean exceeds numerical range".into()),
        }
    }
    pub(super) fn score(
        &self,
        req: &DecisionRequest,
        trial: &Trial,
    ) -> Result<CandidateScore, String> {
        let changes: Vec<_> = trial
            .losses
            .iter()
            .zip(&req.baseline)
            .map(|(y, b)| y - b)
            .collect();
        if !changes.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "loss difference for '{}' exceeds numerical range",
                trial.id
            ));
        }
        let gain = -self.mean(&changes, &self.goal)?;
        let global_regression = self.mean(&changes, &self.all)?;
        let group_regressions: BTreeMap<_, _> = self
            .groups
            .iter()
            .map(|(group, rows)| {
                self.mean(&changes, rows)
                    .map(|value| (group.to_string(), value))
            })
            .collect::<Result<_, _>>()?;
        let (worst_group, &worst_group_regression) = group_regressions
            .iter()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        let &worst = self
            .retain
            .iter()
            .max_by(|&&a, &&b| changes[a].total_cmp(&changes[b]))
            .unwrap();
        let worst_retention = changes[worst];
        let p = &req.policy;
        let mut reasons = Vec::new();
        if trial.scale == 0. {
            reasons.push("zero_scale_control".into());
        }
        if gain < p.min_gain || gain <= p.numeric_tolerance {
            reasons.push("goal_gain".into());
        }
        if exceeds(
            global_regression,
            p.max_global_regression,
            p.numeric_tolerance,
        ) {
            reasons.push("global_regression".into());
        }
        if exceeds(
            worst_group_regression,
            p.max_group_regression,
            p.numeric_tolerance,
        ) {
            reasons.push("group_regression".into());
        }
        if exceeds(worst_retention, p.max_case_regression, p.numeric_tolerance) {
            reasons.push("case_regression".into());
        }
        Ok(CandidateScore {
            id: trial.id.clone(),
            regions: trial.regions.clone(),
            scale: trial.scale,
            eligible: reasons.is_empty(),
            gain,
            global_regression,
            worst_group: worst_group.clone(),
            worst_group_regression,
            group_regressions,
            case_regressions: self
                .cases
                .iter()
                .zip(changes)
                .map(|(c, v)| (c.id.clone(), v))
                .collect(),
            worst_retained_case: self.cases[worst].id.clone(),
            worst_retention,
            reasons,
        })
    }
}
