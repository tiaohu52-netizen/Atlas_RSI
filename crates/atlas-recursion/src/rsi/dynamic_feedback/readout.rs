//! Finite steps for accepted action events on a frozen affine readout.

use super::digest;
use atlas_formula::{library, Axis, Tensor, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

mod event;
mod set_search;

pub(super) use event::probe_nll;
pub use event::Answer;

/// Frozen readout and direction request.
pub const SCHEMA_READOUT_STEP_REQUEST: &str = "atlas.readout_step_request/1";
/// Replayable readout step proposal.
pub const SCHEMA_READOUT_STEP: &str = "atlas.readout_step/1";
/// Public step calculator.
pub const OP_READOUT_STEP: &str = "recursion.readout_step";

/// Partition of probes admitted to the repair calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RepairSplit {
    /// A development panel.
    Dev,
    /// An opened panel explicitly repurposed for repair.
    PostUnseal,
}

/// Terminal feature row and logits measured in the same checkpoint and action order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// Stable observation identity, including the prompt/condition when produced by a backend.
    pub id: String,
    /// Frozen input to the readout.
    pub features: Vec<f64>,
    /// Observed logits in the declared frame.
    pub logits: Vec<f64>,
    /// The action or nonempty set of actions whose combined probability is measured.
    pub answer: Answer,
}

/// Old probe with a fixed reference distribution and a one-sided loss allowance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Anchor {
    /// Current reading for this probe.
    pub probe: Probe,
    /// Logits of the same probe at the reference checkpoint.
    pub reference_logits: Vec<f64>,
    /// Maximum increase in negative log probability, in nats.
    pub loss_limit: f64,
}

/// Caller controls for evaluating the proposed line and comparing it to observations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadoutCaliber {
    /// Positive line endpoint. The search starts from zero.
    pub max_step: f64,
    /// Maximum midpoint evaluations per scalar search (boundary, minimum or event intervals).
    pub max_bisections: u16,
    /// Scale for a newly constructed target score direction.
    pub rate: f64,
    /// Relative cutoff for the row span projection.
    pub relative_cutoff: f64,
    /// Maximum absolute logit drift at the selected step for protected rows.
    /// Also the declared tolerance for a forecast versus a measured child logit.
    pub logit_tolerance: f64,
    /// Declared absolute error bound in nats for a difference of two NLLs.
    pub loss_error_bound: f64,
}

/// Pure calculation with evidence supplied for a frozen encoder and affine head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadoutStepRequest {
    /// Must equal [`SCHEMA_READOUT_STEP_REQUEST`].
    pub schema: String,
    /// Run or experiment identity.
    pub run_id: String,
    /// Frozen encoder identity and feature/action coordinate frame.
    pub frame: String,
    /// Checkpoint that supplied all current logits.
    pub checkpoint: String,
    /// Checkpoint for the original old-task tolerance bands.
    pub reference_checkpoint: String,
    /// Development or explicitly opened study partition.
    pub split: RepairSplit,
    /// Probe to improve.
    pub target: Probe,
    /// Old probes, with per-probe limits relative to the original checkpoint.
    pub anchors: Vec<Anchor>,
    /// Rows whose logits should remain fixed. Can encode a relation such as `[I I]`.
    pub preserve_rows: Vec<Vec<f64>>,
    /// IDs of old probes whose features have been added to the protected span.
    pub fixed_anchors: Vec<String>,
    /// Proposed weight direction, in action-by-feature order. Absent uses the current target score.
    pub direction: Option<Vec<Vec<f64>>>,
    /// Step limits and numerical caliber.
    pub caliber: ReadoutCaliber,
    /// Origin of the supplied logits, features, and frozen-readout assumptions.
    pub provenance: String,
}

/// Status of the bounded, single-direction calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    /// A feasible, improving step was found on the supplied line.
    Proposed,
    /// Zero is outside the declared band. No search from zero was performed.
    BaselineOutsideBand,
    /// No evaluated feasible candidate improved the target beyond the declared error bound.
    NoResolvedGain,
    /// The search did not resolve a positive step within the fixed-row logit tolerance.
    ProtectionUnresolved,
}

/// Forecast at a specific line coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Forecast {
    /// Observation identity.
    pub id: String,
    /// Forecast logits, in action order.
    pub logits: Vec<f64>,
    /// Forecast negative log probability, in nats.
    pub nll: f64,
    /// Forecast increase in NLL from the original old-task reference, when applicable.
    pub old_loss: Option<f64>,
}

/// Bracket for the minimum target NLL over the evaluated feasible interval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetMinimum {
    /// Lower endpoint of the minimizer bracket.
    pub lower: f64,
    /// Upper endpoint of the minimizer bracket.
    pub upper: f64,
}

/// Search coverage when a probe accepts more than one action.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EventSearch {
    /// Right endpoint of the searched line interval.
    pub extent: f64,
    /// Lower bound on attainable target NLL within that search interval.
    pub target_nll_lower_bound: f64,
    /// Number of retained intervals whose bounds may still improve the best assessed point.
    pub pending_intervals: usize,
}

/// Feasibility and forecast in the requested frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StepReading {
    /// Whether this calculation proposes a step.
    pub status: StepStatus,
    /// Last assessed endpoint of a connected feasible prefix, when that prefix is certified.
    pub lower: Option<f64>,
    /// An infeasible endpoint, absent if the requested maximum is feasible.
    pub upper: Option<f64>,
    /// Old probes violating the band at the upper endpoint, or at zero if it is infeasible.
    pub limiting_anchors: Vec<String>,
    /// Whether the excluded upper endpoint also violates the fixed-row logit tolerance.
    pub limited_by_logit_drift: bool,
    /// Actual number of tested line coordinates, including target search.
    pub line_evaluations: usize,
    /// Projected direction before multiplication by the step, in action-by-feature order.
    pub direction: Vec<Vec<f64>>,
    /// Step proposed for external evaluation. Null if the calculation found no supported step.
    pub step: Option<f64>,
    /// Best evaluated target coordinate on the feasible interval.
    pub forecast_step: f64,
    /// Location of the target minimum within the evaluated feasible interval.
    pub target_minimum: Option<TargetMinimum>,
    /// Interval coverage for a set-valued search. Singleton reports keep their original layout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_search: Option<EventSearch>,
    /// Largest absolute predicted logit drift on fixed rows at `forecast_step`.
    pub fixed_logit_drift: Option<f64>,
    /// Target gain at `forecast_step`, in nats.
    pub predicted_gain_nats: Option<f64>,
    /// Target followed by old probes in request order, evaluated at `forecast_step`.
    pub forecast: Vec<Forecast>,
}

/// Versioned proposal that all consumers can recompute from its inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadoutStep {
    /// Must equal [`SCHEMA_READOUT_STEP`].
    pub schema: String,
    /// Exact arguments used to produce the proposal.
    pub request: ReadoutStepRequest,
    /// Finite-step reading.
    pub value: StepReading,
    /// Checkpoint supplying the original reference logits.
    pub reference: String,
    /// Numerical comparison caliber declared by the caller.
    pub uncertainty: ReadoutCaliber,
    /// Source of the input measurement.
    pub provenance: String,
    /// Proposal authority.
    pub authority: String,
    /// Digest of the typed proposal with this field cleared.
    pub proposal_digest: String,
}

impl ReadoutStepRequest {
    fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_READOUT_STEP_REQUEST
            || [
                &self.run_id,
                &self.frame,
                &self.checkpoint,
                &self.reference_checkpoint,
                &self.provenance,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err(
                "readout step requires schema, run, frame, both checkpoints and provenance".into(),
            );
        }
        let width = self.target.features.len();
        let actions = self.target.logits.len();
        let mut ids = BTreeSet::new();
        if width == 0 || actions == 0 || self.anchors.is_empty() {
            return Err(
                "readout step requires nonempty feature and action axes and an old reference panel"
                    .into(),
            );
        }
        for probe in probes(self) {
            if probe.id.trim().is_empty()
                || !ids.insert(probe.id.as_str())
                || !probe.answer.valid(actions)
                || !finite_row(&probe.features, width)
                || !finite_row(&probe.logits, actions)
            {
                return Err(format!(
                    "invalid shape, action or repeated probe id `{}`",
                    probe.id
                ));
            }
        }
        for anchor in &self.anchors {
            if !finite_row(&anchor.reference_logits, actions)
                || !nonnegative(anchor.loss_limit)
                || (self.checkpoint == self.reference_checkpoint
                    && anchor.reference_logits != anchor.probe.logits)
            {
                return Err(format!(
                    "invalid or conflicting original reference for `{}`",
                    anchor.probe.id
                ));
            }
        }
        let mut fixed = BTreeSet::new();
        if self
            .fixed_anchors
            .iter()
            .any(|id| !fixed.insert(id) || !self.anchors.iter().any(|a| &a.probe.id == id))
        {
            return Err("fixed_anchors must name distinct old probes".into());
        }
        if self.preserve_rows.iter().any(|row| !finite_row(row, width))
            || self
                .direction
                .as_ref()
                .is_some_and(|d| d.len() != actions || d.iter().any(|row| !finite_row(row, width)))
        {
            return Err("invalid protected span or weight direction in the declared frame".into());
        }
        let c = &self.caliber;
        if !nonnegative(c.max_step)
            || c.max_step == 0.0
            || !nonnegative(c.rate)
            || c.rate == 0.0
            || !nonnegative(c.relative_cutoff)
            || c.relative_cutoff >= 1.0
            || !nonnegative(c.loss_error_bound)
            || !nonnegative(c.logit_tolerance)
        {
            return Err("invalid finite-step budget or numerical caliber".into());
        }
        Ok(())
    }
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

pub(super) fn finite_row(row: &[f64], width: usize) -> bool {
    row.len() == width && row.iter().all(|x| x.is_finite())
}

pub(super) fn probes(request: &ReadoutStepRequest) -> impl Iterator<Item = &Probe> {
    std::iter::once(&request.target).chain(request.anchors.iter().map(|a| &a.probe))
}

fn matrix<'a>(items: impl IntoIterator<Item = &'a [f64]>, cols: usize) -> Value {
    let data: Vec<f64> = items.into_iter().flatten().copied().collect();
    Value::Matrix {
        rows: data.len() / cols,
        cols,
        data,
    }
}

fn eval(name: &str, args: &[Value]) -> Result<Value, String> {
    library()
        .eval(name, args)
        .ok_or_else(|| format!("missing formula `{name}`"))?
        .map_err(|err| format!("{name}: {err}"))
}

pub(super) fn nll(logits: Value, answers: &[usize]) -> Result<Vec<f64>, String> {
    let value = eval(
        "nll",
        &[
            logits,
            Value::Vector(answers.iter().map(|&i| i as f64).collect()),
        ],
    )?;
    Ok(value.elements().to_vec())
}

fn projected_direction(request: &ReadoutStepRequest, fixed: &Value) -> Result<Value, String> {
    let x = &request.target.features;
    let project = |value: Value| {
        if fixed.count() == 0 {
            Ok(value)
        } else {
            eval(
                "readout_span_residual",
                &[
                    fixed.clone(),
                    value,
                    Value::Scalar(request.caliber.relative_cutoff),
                ],
            )
        }
    };
    if let Some(direction) = &request.direction {
        let projected = project(matrix(direction.iter().map(Vec::as_slice), x.len()))?;
        // The generic projection's row axis denotes actions for this operand.
        return Ok(Value::Matrix {
            rows: direction.len(),
            cols: x.len(),
            data: projected.elements().to_vec(),
        });
    }
    let score = eval(
        "readout_target_score",
        &[
            Value::Vector(request.target.logits.clone()),
            event::conditional(&request.target.logits, &request.target.answer)?,
        ],
    )?;
    let residual = project(matrix([x.as_slice()], x.len()))?;
    eval(
        "readout_rank_one",
        &[
            Value::Matrix {
                rows: answer_width(request),
                cols: 1,
                data: score.elements().to_vec(),
            },
            matrix([residual.elements()], x.len()),
            Value::Scalar(request.caliber.rate),
        ],
    )
}

fn answer_width(request: &ReadoutStepRequest) -> usize {
    request.target.logits.len()
}

struct Line<'a> {
    request: &'a ReadoutStepRequest,
    start: Value,
    velocity: Value,
    answers: Vec<&'a Answer>,
    references: Vec<f64>,
    fixed_speed: Option<f64>,
}

#[derive(Clone)]
struct Trial {
    step: f64,
    logits: Value,
    losses: Vec<f64>,
    violations: Vec<String>,
    fixed_drift: Option<f64>,
}

impl Line<'_> {
    fn at(&self, step: f64) -> Result<Trial, String> {
        let logits = eval(
            "readout_line_logits",
            &[
                self.start.clone(),
                self.velocity.clone(),
                Value::Scalar(step),
            ],
        )?;
        let losses = event::batch_nll(&logits, answer_width(self.request), &self.answers)?;
        let mut violations = Vec::new();
        for ((anchor, initial), loss) in self
            .request
            .anchors
            .iter()
            .zip(&self.references)
            .zip(&losses[1..])
        {
            if !within_band(
                *loss,
                *initial,
                anchor,
                self.request.caliber.loss_error_bound,
            ) {
                violations.push(anchor.probe.id.clone());
            }
        }
        Ok(Trial {
            step,
            logits,
            losses,
            violations,
            fixed_drift: self.fixed_speed.map(|speed| step * speed),
        })
    }

    fn drift_exceeds_tolerance(&self, trial: &Trial) -> bool {
        trial
            .fixed_drift
            .is_some_and(|drift| drift > self.request.caliber.logit_tolerance)
    }

    fn feasible(&self, trial: &Trial) -> bool {
        trial.violations.is_empty() && !self.drift_exceeds_tolerance(trial)
    }

    fn target_slope(&self, trial: &Trial) -> Result<f64, String> {
        let actions = answer_width(self.request);
        let logits = &trial.logits.elements()[..actions];
        let slope = eval(
            "readout_target_slope",
            &[
                Value::Vector(logits.to_vec()),
                event::conditional(logits, &self.request.target.answer)?,
                Value::Vector(self.velocity.elements()[..actions].to_vec()),
            ],
        )?;
        Ok(slope.elements()[0])
    }

    fn last_feasible(
        &self,
        zero: &Trial,
        evaluations: &mut usize,
    ) -> Result<(Trial, Option<Trial>), String> {
        let mut high = self.at(self.request.caliber.max_step)?;
        *evaluations += 1;
        if self.feasible(&high) {
            return Ok((high, None));
        }
        let mut low = zero.clone();
        // Each old NLL sublevel set is convex. Absolute drift grows linearly from zero.
        for _ in 0..self.request.caliber.max_bisections {
            let mid = midpoint(low.step, high.step);
            if mid == low.step || mid == high.step {
                break;
            }
            let trial = self.at(mid)?;
            *evaluations += 1;
            if self.feasible(&trial) {
                low = trial;
            } else {
                high = trial;
            }
        }
        Ok((low, Some(high)))
    }

    fn minimize_target(
        &self,
        zero: &Trial,
        limit: Trial,
        evaluations: &mut usize,
    ) -> Result<(Trial, TargetMinimum), String> {
        let point = |step| TargetMinimum {
            lower: step,
            upper: step,
        };
        if limit.step == 0.0 || self.target_slope(zero)? >= 0.0 {
            return Ok((zero.clone(), point(0.0)));
        }
        if self.target_slope(&limit)? <= 0.0 {
            let step = limit.step;
            return Ok((limit, point(step)));
        }

        let mut interval = TargetMinimum {
            lower: 0.0,
            upper: limit.step,
        };
        let mut best = if limit.losses[0] < zero.losses[0] {
            limit
        } else {
            zero.clone()
        };
        // The target derivative is monotone: its second derivative is the
        // categorical variance of the logit velocity. Bracket its zero.
        for _ in 0..self.request.caliber.max_bisections {
            let mid = midpoint(interval.lower, interval.upper);
            if mid == interval.lower || mid == interval.upper {
                break;
            }
            let trial = self.at(mid)?;
            *evaluations += 1;
            let slope = self.target_slope(&trial)?;
            if self.feasible(&trial) && trial.losses[0] < best.losses[0] {
                best = trial;
            }
            if slope < 0.0 {
                interval.lower = mid;
            } else {
                interval.upper = mid;
            }
        }
        Ok((best, interval))
    }
}

fn midpoint(low: f64, high: f64) -> f64 {
    low + (high - low) * 0.5
}

pub(super) fn within_band(nll: f64, reference: f64, anchor: &Anchor, error_bound: f64) -> bool {
    nll - reference <= anchor.loss_limit - error_bound
}

fn evaluate(request: &ReadoutStepRequest) -> Result<StepReading, String> {
    let width = request.target.features.len();
    let actions = answer_width(request);
    let fixed = matrix(
        request.preserve_rows.iter().map(Vec::as_slice).chain(
            request
                .anchors
                .iter()
                .filter(|a| request.fixed_anchors.contains(&a.probe.id))
                .map(|a| a.probe.features.as_slice()),
        ),
        width,
    );
    let direction = projected_direction(request, &fixed)?;
    let velocity = eval(
        "readout_logit_velocity",
        &[
            matrix(probes(request).map(|p| p.features.as_slice()), width),
            direction.clone(),
        ],
    )?;
    let fixed_speed = if fixed.count() != 0 {
        Some(
            eval("readout_logit_velocity", &[fixed, direction.clone()])?
                .elements()
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f64::max),
        )
    } else {
        None
    };
    let start = Value::Tensor(Tensor::new(
        vec![
            Axis::named("pos", request.anchors.len() + 1),
            Axis::named("vocab", actions),
        ],
        probes(request)
            .flat_map(|p| p.logits.iter().copied())
            .collect(),
    ));
    let line = Line {
        request,
        start,
        velocity,
        answers: probes(request).map(|p| &p.answer).collect(),
        references: event::batch_nll(
            &matrix(
                request
                    .anchors
                    .iter()
                    .map(|a| a.reference_logits.as_slice()),
                actions,
            ),
            actions,
            &request
                .anchors
                .iter()
                .map(|a| &a.probe.answer)
                .collect::<Vec<_>>(),
        )?,
        fixed_speed,
    };
    let zero = line.at(0.0)?;
    let target_nll = zero.losses[0];
    let mut reading = StepReading {
        status: StepStatus::BaselineOutsideBand,
        lower: None,
        upper: None,
        limiting_anchors: zero.violations.clone(),
        limited_by_logit_drift: false,
        line_evaluations: 1,
        direction: direction
            .elements()
            .chunks_exact(width)
            .map(<[f64]>::to_vec)
            .collect(),
        step: None,
        forecast_step: 0.0,
        target_minimum: None,
        event_search: None,
        fixed_logit_drift: None,
        predicted_gain_nats: None,
        forecast: Vec::new(),
    };
    let best = if line.feasible(&zero) {
        let convex_anchors = line.answers[1..].iter().all(|a| a.single().is_some());
        let limit = if convex_anchors {
            let (limit, excluded) = line.last_feasible(&zero, &mut reading.line_evaluations)?;
            reading.lower = Some(limit.step);
            if let Some(high) = excluded {
                reading.upper = Some(high.step);
                reading.limited_by_logit_drift = line.drift_exceeds_tolerance(&high);
                reading.limiting_anchors = high.violations;
            }
            limit
        } else {
            reading.line_evaluations += 1;
            line.at(request.caliber.max_step)?
        };
        let best = if convex_anchors && request.target.answer.single().is_some() {
            let (best, minimum) =
                line.minimize_target(&zero, limit, &mut reading.line_evaluations)?;
            reading.target_minimum = Some(minimum);
            best
        } else {
            let (best, coverage) =
                set_search::minimize(&line, &zero, limit, &mut reading.line_evaluations)?;
            reading.event_search = Some(coverage);
            best
        };
        let gain = target_nll - best.losses[0];
        reading.predicted_gain_nats = Some(gain);
        reading.status = if reading.lower == Some(0.0) && reading.limited_by_logit_drift {
            StepStatus::ProtectionUnresolved
        } else if gain > request.caliber.loss_error_bound {
            reading.step = Some(best.step);
            StepStatus::Proposed
        } else {
            StepStatus::NoResolvedGain
        };
        best
    } else {
        zero
    };
    reading.forecast_step = best.step;
    reading.fixed_logit_drift = best.fixed_drift;
    reading.forecast = probes(request)
        .zip(best.logits.elements().chunks_exact(actions))
        .zip(&best.losses)
        .enumerate()
        .map(|(i, ((probe, logits), &nll))| Forecast {
            id: probe.id.clone(),
            logits: logits.to_vec(),
            nll,
            old_loss: i.checked_sub(1).map(|j| nll - line.references[j]),
        })
        .collect();
    Ok(reading)
}

/// Evaluate one step proposal from frozen observations and the caller's budget.
pub fn propose(request: &ReadoutStepRequest) -> Result<ReadoutStep, String> {
    request.validate()?;
    let mut proposal = ReadoutStep {
        schema: SCHEMA_READOUT_STEP.into(),
        request: request.clone(),
        value: evaluate(request)?,
        reference: request.reference_checkpoint.clone(),
        uncertainty: request.caliber.clone(),
        provenance: request.provenance.clone(),
        authority: super::PROPOSAL_AUTHORITY.into(),
        proposal_digest: String::new(),
    };
    proposal.proposal_digest = digest(&proposal)?;
    Ok(proposal)
}

/// Check the arithmetic and binding of a supplied proposal before using it.
pub fn violations(report: &ReadoutStep) -> Vec<String> {
    match propose(&report.request) {
        Ok(replay) if replay == *report => Vec::new(),
        Ok(_) => vec!["readout step differs from its recalculated proposal".into()],
        Err(reason) => vec![reason],
    }
}
