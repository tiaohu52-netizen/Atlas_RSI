//! Synthetic two-call recurrence, not a full Transformer. In each round, select expert 0
//! below the threshold and 1 at or above it, then compute `(w + expert_weight) * state`.
//! The physical parent reads the same `w` twice; unrolling changes ownership, not the map.

use super::surface::{Answer, Hypothesis, Question, Trial};
use atlas_composition::{CompositionArms, CompositionReading};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod forecast;
mod model;
#[cfg(test)]
mod tests;

pub use forecast::routing_factors;

/// The public parameters of this controlled routing experiment (not an observed run).
pub const SCHEMA_ROUTING_CASE: &str = "atlas.routing_case/1";
/// Pre-observation factors for downstream algebraic forecasts, not a forecast or reading.
pub const SCHEMA_ROUTING_FACTORS: &str = "atlas.routing_factors/1";
pub(super) const REROUTE_TARGET: &str = "reroute_contribution";

/// Request-only model premises. There is no final forward, four-arm residual or answer here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingFactors {
    pub schema: String,
    /// Physical condition digest; revision labels are not independent samples.
    pub subject: String,
    /// Algebraic intermediate state under the declared first-slot edit, not a final output.
    pub edited_state: f64,
    /// Second-gate expert coefficient at the unedited intermediate state.
    pub base_expert_weight: f64,
    /// Second-gate expert coefficient at the edited intermediate state.
    pub edited_expert_weight: f64,
}

/// One input and both revisions of the parameter fixture. No implicit model defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingCase {
    pub input: f64,
    pub shared_weight: f64,
    /// Additive physical edit; copied to each edited slot when unrolled.
    pub weight_delta: f64,
    pub expert_weights: [f64; 2],
    pub threshold: f64,
    pub base_version: u64,
    pub edited_version: u64,
    /// Absolute tolerance for the composition verdict, not for the gate or predictions.
    pub tolerance: f64,
}

/// `slot` is the physical parameter index within this run. The gate witness is retained
/// even when its decision is overridden; `output` is the executed expert's output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingRound {
    pub slot: usize,
    pub version: u64,
    pub weight: f64,
    pub input: f64,
    pub natural_expert: usize,
    pub executed_expert: usize,
    pub output: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingRun {
    /// `None` means both gates are natural. A clamp only affects the second call.
    pub fixed_second_expert: Option<usize>,
    pub rounds: [RoutingRound; 2],
}

impl RoutingRun {
    fn output(&self) -> f64 {
        self.rounds[1].output
    }
}

/// Only the first unrolled copy may be edited in these four runs. The clamp is the
/// second expert actually selected by the unedited, natural run, never its output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingArms {
    pub unedited_fixed: RoutingRun,
    pub edited_fixed: RoutingRun,
    pub unedited_natural: RoutingRun,
    pub edited_natural: RoutingRun,
}

/// Measurements of this synthetic recurrence and the four-arm arithmetic on them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingReading {
    /// Scope of the evidence when the reading is detached from this module.
    pub scope: String,
    pub request: RoutingCase,
    pub parent_baseline: RoutingRun,
    pub parent_edited: RoutingRun,
    pub arms: RoutingArms,
    /// A fresh forward with the edit applied to *both* derived copies.
    pub synchronized_copies: RoutingRun,
    /// All three deltas are final natural-route outputs minus their own unedited baseline.
    pub physical_edit_delta: f64,
    pub first_copy_delta: f64,
    pub synchronized_delta: f64,
    /// Post-execution, signed difference-in-differences; not an input to any forecast.
    pub interaction: CompositionReading,
}

fn finite(value: f64, quantity: &str) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("routing: non-finite {quantity}"))
    }
}

impl RoutingCase {
    /// Physical condition only: revision labels and the reporting tolerance do not
    /// create another independent sample of the same recurrence.
    pub fn condition_digest(&self) -> Result<String, String> {
        super::digest(&(
            "routing",
            self.input,
            self.shared_weight,
            self.weight_delta,
            self.expert_weights,
            self.threshold,
        ))
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        for (quantity, value) in [
            ("input", self.input),
            ("shared_weight", self.shared_weight),
            ("weight_delta", self.weight_delta),
            ("expert_weights[0]", self.expert_weights[0]),
            ("expert_weights[1]", self.expert_weights[1]),
            ("threshold", self.threshold),
            ("tolerance", self.tolerance),
        ] {
            finite(value, quantity)?;
        }
        if self.tolerance < 0.0 {
            return Err("routing: negative interaction tolerance".into());
        }
        Ok(())
    }
}

impl RoutingArms {
    fn interaction(&self, spec: &RoutingCase) -> Result<CompositionReading, String> {
        // A = edit call 1, B = release the call-2 clamp. Thus AB-A-B+base is
        // the natural edit effect less the same edit effect holding the route fixed.
        let cells = [
            ("base", "unedited, fixed", &self.unedited_fixed),
            ("edit", "first copy edited, fixed", &self.edited_fixed),
            ("natural", "unedited, natural", &self.unedited_natural),
            (
                "edit+natural",
                "first copy edited, natural",
                &self.edited_natural,
            ),
        ];
        let arms = CompositionArms {
            schema: "atlas.composition_arms/1".into(),
            subject: spec.condition_digest()?,
            arms: cells
                .iter()
                .map(|(id, _, run)| (id.to_string(), vec![run.output()]))
                .collect(),
            arm_descriptors: cells
                .iter()
                .map(|(id, note, _)| (id.to_string(), note.to_string()))
                .collect(),
        };
        let reading =
            atlas_composition::evaluate_interaction(&arms, ("edit", "natural"), spec.tolerance)?;
        // The component validates inputs, but finite arms can overflow its subtraction.
        finite(reading.interaction[0], "observed reroute_contribution")?;
        Ok(reading)
    }
}

/// Commit request-only algebraic forecasts first. Reveal truths from separate f64
/// forwards; in particular a forecast does not get replaced when rounding disagrees.
pub fn study(spec: &RoutingCase) -> Result<(RoutingReading, Vec<Trial>), String> {
    let (physical_question, reroute_question) = forecast::questions(spec)?;
    let reading = observe(spec)?;
    let trials = vec![
        Trial {
            question: physical_question,
            truth: Answer::Value(reading.physical_edit_delta),
        },
        reroute_trial(&reading, reroute_question),
    ];
    Ok((reading, trials))
}

/// The panel tests one public target, not the other built-in routing forecasts. Take an
/// already committed menu; neither the four-arm execution nor its truth can construct it.
pub(super) fn study_panel(
    spec: &RoutingCase,
    question: Question,
) -> Result<(RoutingReading, Vec<Trial>), String> {
    spec.validate()?;
    let reading = observe(spec)?;
    let trial = reroute_trial(&reading, question);
    Ok((reading, vec![trial]))
}

fn reroute_trial(reading: &RoutingReading, question: Question) -> Trial {
    Trial {
        question,
        truth: Answer::Value(reading.interaction.interaction[0]),
    }
}

/// Same independent forwards in the ordinary specimen and in every panel/ablation arm.
fn observe(spec: &RoutingCase) -> Result<RoutingReading, String> {
    use model::Binding::{Copies, Shared};

    let parent = model::Parameter::from_case(spec);
    let copies = parent.unroll();
    let edited = parent.edit(spec)?;
    let first_only = [copies[0].edit(spec)?, copies[1]];
    let synchronized = [first_only[0], copies[1].edit(spec)?];

    let parent_baseline = model::run(spec, Shared(&parent), None)?;
    let parent_edited = model::run(spec, Shared(&edited), None)?;
    let unedited_natural = model::run(spec, Copies(&copies), None)?;
    let clamp = Some(unedited_natural.rounds[1].executed_expert);
    let arms = RoutingArms {
        unedited_fixed: model::run(spec, Copies(&copies), clamp)?,
        edited_fixed: model::run(spec, Copies(&first_only), clamp)?,
        edited_natural: model::run(spec, Copies(&first_only), None)?,
        unedited_natural,
    };
    let synchronized_copies = model::run(spec, Copies(&synchronized), None)?;
    let physical_edit_delta = finite(
        parent_edited.output() - parent_baseline.output(),
        "observed physical_edit_delta",
    )?;
    let first_copy_delta = finite(
        arms.edited_natural.output() - arms.unedited_natural.output(),
        "observed first_copy_delta",
    )?;
    let synchronized_delta = finite(
        synchronized_copies.output() - arms.unedited_natural.output(),
        "observed synchronized_delta",
    )?;
    let interaction = arms.interaction(spec)?;
    Ok(RoutingReading {
        scope: "synthetic-only: two-call scalar recurrence, not a full Transformer".into(),
        request: spec.clone(),
        parent_baseline,
        parent_edited,
        arms,
        synchronized_copies,
        physical_edit_delta,
        first_copy_delta,
        synchronized_delta,
        interaction,
    })
}
