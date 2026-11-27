use super::interaction::{interaction_evidence, Interaction, InteractionGap};
use super::score::{CandidateScore, Panels};
use atlas_core::cooperative_edit::{CaseRole, CaseSplit, EditPolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Input schema for paired trial comparison.
pub const SCHEMA_DECISION_REQUEST: &str = "atlas.cooperative_decision_request/1";
/// Result schema for a measured selection or veto.
pub const SCHEMA_DECISION: &str = "atlas.cooperative_decision/1";

/// A selection split or an independent audit of a frozen program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Rank all supplied development candidates.
    Validation,
    /// Evaluate one previously selected candidate.
    Audit,
}

impl Phase {
    fn split(self) -> CaseSplit {
        match self {
            Self::Validation => CaseSplit::Validation,
            Self::Audit => CaseSplit::Audit,
        }
    }
}

/// Row identity and declared population weight, in the same order for every measured arm.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionCase {
    /// Identity of this position/trajectory measurement.
    pub id: String,
    /// Must agree with the enclosing comparison phase.
    pub split: CaseSplit,
    /// A target to improve or a behavior to preserve.
    pub role: CaseRole,
    /// Caller-declared subgroup used in regression checks.
    pub group: String,
    /// Positive finite case weight used in the panel and subgroup means.
    pub weight: f64,
}

/// A single program trial on the same base state, with one loss per declared case.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    /// Identity of the actual trial.
    pub id: String,
    /// Unique region identities applied together.
    pub regions: Vec<String>,
    /// Step size applied to each included region direction.
    pub scale: f64,
    /// Finite trial losses in the declared case order.
    pub losses: Vec<f64>,
}

/// Complete matched evidence for one split at a single model boundary.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    /// Must equal `atlas.cooperative_decision_request/1`.
    pub schema: String,
    /// Selection or frozen audit.
    pub phase: Phase,
    /// Fixed row coordinates and weighting.
    pub cases: Vec<DecisionCase>,
    /// Unedited losses in the same order as all trials.
    pub baseline: Vec<f64>,
    /// Arms for which matched measurements were obtained.
    pub candidates: Vec<Trial>,
    /// Controls declared before comparing trials.
    pub policy: EditPolicy,
    /// Unit shared by baseline, candidate losses, and regression limits. Defaults to nats for NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// Per-program constraints, measured interactions and the winning or vetoed comparison.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct Decision {
    /// Result schema ID.
    pub schema: String,
    /// Evaluated split.
    pub phase: Phase,
    /// Selection proposes an arm. The resident worker owns verification and adoption.
    pub selected: Option<String>,
    /// Selected, no candidates, or no eligible candidate.
    pub status: String,
    /// Coordinates of the per-observation contrasts.
    pub case_ids: Vec<String>,
    /// All measured arms, in request order.
    pub candidates: Vec<CandidateScore>,
    /// Paired contrasts on arms with both singleton controls at equal scale.
    pub interactions: Vec<Interaction>,
    /// Comparisons for which the supplied measurements do not identify a pair effect.
    pub interaction_gaps: Vec<InteractionGap>,
    /// Applied controls, including the numerical tolerance.
    pub policy: EditPolicy,
    /// Loss unit declared by the measurement producer.
    pub unit: String,
    /// Meaning of the common comparison measurements.
    pub reference: String,
    /// Numerical and population scope of the decision.
    pub uncertainty: String,
    /// Binds case order, role, weights, every baseline and trial measurement, and policy.
    pub request_digest: String,
}

pub(super) fn scale_key(scale: f64) -> u64 {
    if scale == 0.0 {
        0
    } else {
        scale.to_bits()
    }
}

fn validate(req: &DecisionRequest) -> Result<(), String> {
    if req.schema != SCHEMA_DECISION_REQUEST {
        return Err("invalid cooperative decision schema".into());
    }
    if req.unit.as_ref().is_some_and(|u| u.trim().is_empty()) {
        return Err("loss unit must be nonempty".into());
    }
    let p = &req.policy;
    if ![
        p.min_gain,
        p.max_global_regression,
        p.max_group_regression,
        p.max_case_regression,
        p.numeric_tolerance,
    ]
    .iter()
    .all(|v| v.is_finite() && *v >= 0.)
    {
        return Err(
            "gain, retention bands and numerical tolerance must be finite and nonnegative".into(),
        );
    }
    let n = req.cases.len();
    let aligned = |values: &[f64]| values.len() == n && values.iter().all(|v| v.is_finite());
    if n == 0 || !aligned(&req.baseline) {
        return Err("a finite baseline is required for every declared case".into());
    }
    if req.phase == Phase::Audit && req.candidates.len() != 1 {
        return Err("audit accepts exactly one previously frozen candidate".into());
    }
    let mut seen = BTreeSet::new();
    for case in &req.cases {
        if case.id.trim().is_empty()
            || case.group.trim().is_empty()
            || !seen.insert(&case.id)
            || case.split != req.phase.split()
            || !(case.weight.is_finite() && case.weight > 0.)
        {
            return Err(format!(
                "case '{}' has duplicate/empty identity, wrong split or invalid weight",
                case.id
            ));
        }
    }
    if ![CaseRole::Goal, CaseRole::Retain]
        .iter()
        .all(|r| req.cases.iter().any(|c| &c.role == r))
    {
        return Err("goal and retain observations are both required on this split".into());
    }
    let mut names = BTreeSet::new();
    let mut programs = BTreeSet::new();
    for trial in &req.candidates {
        let regions: BTreeSet<_> = trial.regions.iter().collect();
        if trial.id.trim().is_empty()
            || !names.insert(&trial.id)
            || !trial.scale.is_finite()
            || trial.regions.is_empty()
            || regions.len() != trial.regions.len()
            || regions.iter().any(|r| r.trim().is_empty())
            || !programs.insert((scale_key(trial.scale), regions))
            || !aligned(&trial.losses)
        {
            return Err(format!(
                "candidate '{}' has invalid/duplicate coordinates or misaligned losses",
                trial.id
            ));
        }
    }
    Ok(())
}

/// Rank feasible programs on validation evidence or veto a single program on independent audit data.
pub fn decide(req: &DecisionRequest) -> Result<Decision, String> {
    validate(req)?;
    let digest = atlas_capability::cooperation::digest(req)?;
    let panels = Panels::new(&req.cases);
    let candidates = req
        .candidates
        .iter()
        .map(|trial| panels.score(req, trial))
        .collect::<Result<Vec<_>, _>>()?;
    // Compare each gain to the same maximum. Pairwise tolerance-based sorting is
    // non-transitive and would make the selected program depend on trial order.
    let best_gain = candidates
        .iter()
        .filter(|c| c.eligible)
        .map(|c| c.gain)
        .reduce(f64::max);
    let selected = best_gain.and_then(|best| {
        candidates
            .iter()
            .filter(|c| c.eligible && best - c.gain <= req.policy.numeric_tolerance)
            .map(|c| &c.id)
            .min()
            .cloned()
    });
    let status = if selected.is_some() {
        "selected"
    } else if candidates.is_empty() {
        "no_candidates"
    } else {
        "no_eligible_candidate"
    };
    let (interactions, interaction_gaps) = interaction_evidence(req, &digest)?;
    Ok(Decision{
        schema:SCHEMA_DECISION.into(),phase:req.phase,selected,status:status.into(),
        case_ids:req.cases.iter().map(|c|c.id.clone()).collect(),
        candidates,interactions,interaction_gaps,policy:req.policy.clone(),
        unit:req.unit.clone().unwrap_or_else(|| "nat".into()),reference:"paired baseline losses in declared case order".into(),
        uncertainty:"Empirical panel differences with the caller's numerical comparison band; population uncertainty is not estimated.".into(),
        request_digest:digest,
    })
}
