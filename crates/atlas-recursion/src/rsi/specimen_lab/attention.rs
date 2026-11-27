//! A pair of causal attention specimens derived from one parent. An output-only
//! observer cannot see a KV slot identity. A physical V edit can expose it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::surface::{Answer, Hypothesis, Question, Trial};

mod executor;
mod math;
mod theory;

pub use executor::{Binding, EditReading, ForwardTrace, PositionReading, SlotWrite};
pub use theory::EditForecast;

/// Precision of stored Q/K/V/output projection coefficients, including edited V.
/// Inputs, attention, reductions and differences are evaluated in binary64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ParameterDtype {
    /// IEEE binary64 storage.
    F64,
    /// Round to IEEE binary32 on each parameter write, then widen for arithmetic.
    F32,
}

impl ParameterDtype {
    fn store(self, value: f64) -> Result<f64, String> {
        let value = match self {
            Self::F64 => value,
            Self::F32 => f64::from(value as f32),
        };
        math::finite(value, "parameter storage conversion")
    }
}

/// A scalar input per token, with vector-valued linear projections and no bias,
/// positional transform or dropout. All coordinates are zero-based.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttentionCase {
    /// Entire sequence; the causal mask at t is exactly 0..=t.
    pub input: Vec<f64>,
    /// [query head][key coordinate]. Head h projects x to x * query[h].
    pub query: Vec<Vec<f64>>,
    /// [parent KV group][key coordinate]. Groups are contiguous and equally sized.
    pub key: Vec<Vec<f64>>,
    /// [parent KV group][value coordinate]. Key and value widths may differ.
    pub value: Vec<Vec<f64>>,
    /// [query head][value coordinate]. Dot with each head output, then sum heads.
    pub readout: Vec<Vec<f64>>,
    /// Position for the edit, gradient and blind-question readouts; all rows still run.
    pub position: usize,
    /// Edit the physical V coefficient used by this logical query head.
    pub edit_head: usize,
    /// Coordinate of the V projection coefficient, not an activation or cache index.
    pub edit_coordinate: usize,
    /// Add this to the stored baseline coefficient, then round to parameter_dtype.
    pub edit_delta: f64,
    /// Requested parameter storage precision; no implicit precision or casts on input.
    pub parameter_dtype: ParameterDtype,
    /// Absolute tolerance for comparisons, not a bound on all floating-point error.
    pub abs_tolerance: f64,
}

impl AttentionCase {
    /// Identity of the executed experiment, not of its scoring policy. Distinct
    /// spellings of signed zero and requests rounded to the same physical write
    /// cannot make new held-out cases. Store full matrices, preserving axes.
    pub(super) fn condition_digest(&self) -> Result<String, String> {
        let group_size = self.validate()?;
        let dtype = self.parameter_dtype;
        let zero = |v: f64| if v == 0.0 { 0.0 } else { v };
        let stored = |rows: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, String> {
            rows.iter()
                .map(|row| row.iter().map(|&x| dtype.store(x).map(zero)).collect())
                .collect()
        };
        let value = stored(&self.value)?;
        let before = value[self.edit_head / group_size][self.edit_coordinate];
        let after = zero(dtype.store(before + self.edit_delta)?);
        super::digest(&(
            "attention",
            dtype,
            self.input.iter().copied().map(zero).collect::<Vec<_>>(),
            stored(&self.query)?,
            stored(&self.key)?,
            value,
            stored(&self.readout)?,
            self.position,
            self.edit_head,
            self.edit_coordinate,
            after,
        ))
    }

    fn validate(&self) -> Result<usize, String> {
        let heads = self.query.len();
        let groups = self.key.len();
        // This is the structural primitive used to construct BOTH the slot map and its lift.
        let group = atlas_attention::archmech::group_size(
            u32::try_from(heads).map_err(|_| "query head count exceeds group_size's u32 port")?,
            u32::try_from(groups).map_err(|_| "KV group count exceeds group_size's u32 port")?,
        )
        .map_err(|e| format!("attention.group_size: {}", e.reason()))?;
        let width = math::matrix_width("query", &self.query, heads)?;
        if math::matrix_width("key", &self.key, groups)? != width {
            return Err("query and key coordinate widths differ".into());
        }
        let value_width = math::matrix_width("value", &self.value, groups)?;
        if math::matrix_width("readout", &self.readout, heads)? != value_width {
            return Err("readout and value coordinate widths differ".into());
        }
        if self.input.is_empty() || self.position >= self.input.len() {
            return Err("position requires a nonempty input and a query inside that input".into());
        }
        if self.edit_head >= heads || self.edit_coordinate >= value_width {
            return Err("edit_head or edit_coordinate is outside its projection".into());
        }
        if self.input.iter().any(|x| !x.is_finite()) || !self.edit_delta.is_finite() {
            return Err("input and edit_delta must be finite".into());
        }
        if !self.abs_tolerance.is_finite() || self.abs_tolerance < 0.0 {
            return Err("abs_tolerance must be finite and nonnegative".into());
        }
        Ok(group as usize)
    }
}

/// Sealed witness for the predicate “does the selected head share its KV slot
/// with another head?” Hypothesis class: exactly the two baseline constructions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputOnlyWitness {
    /// Heads bound to the selected physical slot in the shared model.
    pub shared_bound_heads: Vec<usize>,
    /// Heads bound to the selected physical slot in the expanded model.
    pub expanded_bound_heads: Vec<usize>,
    /// Unidentifiable iff the two output-equivalent baselines disagree on the predicate.
    pub answer: Answer,
}

/// Researcher-side certificate. Only `Question` is passed to a blind selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionReading {
    /// Replays the weights, observation position, requested edit, precision and tolerance.
    pub conditions: AttentionCase,
    /// Number of query heads per parent KV group, from the attention quotient primitive.
    pub group_size: usize,
    /// Logical head → physical slot → parent group, before and after shared-side edits.
    pub shared_binding: Binding,
    /// Expanded-side map. Equal-valued slots here are independent writable copies.
    pub expanded_binding: Binding,
    /// Unedited shared execution.
    pub shared_baseline: ForwardTrace,
    /// Unedited expanded execution (not a clone of the shared trace).
    pub expanded_baseline: ForwardTrace,
    /// A single physical write to the shared model.
    pub shared_edit: EditReading,
    /// A single physical write to the selected expanded copy.
    pub single_copy_edit: EditReading,
    /// A write to every expanded copy descended from the selected parent slot.
    pub synchronized_edit: EditReading,
    /// Largest absolute baseline difference over every head coordinate and readout, all rows.
    pub baseline_max_abs_difference: f64,
    /// Same comparison after the shared and synchronized edits, respectively.
    pub synchronized_max_abs_difference: f64,
    /// Difference of the observed readout deltas at the requested position, shared minus local.
    pub shared_minus_single_delta: f64,
    /// Whether that difference exceeds the request's absolute tolerance.
    pub edits_distinguishable: bool,
    /// Independently forecast before execution; no observed activations, edits or logits as inputs.
    pub forecast: EditForecast,
    /// Measured shared readout difference divided by the actual stored change. None for zero step.
    pub observed_shared_secant: Option<f64>,
    /// Constructive output-only ambiguity (or the singleton-group negative control).
    pub output_only_witness: OutputOnlyWitness,
}

fn hypothesis(theory: &str, prediction: Answer) -> Hypothesis {
    Hypothesis {
        theory: theory.into(),
        prediction,
    }
}

// No model, bindings, case ID, prefix or oracle values are available here. The
// same three proposals, including their order and values, apply even when g=1.
fn output_only_question() -> Question {
    Question {
        target: "output_only_sharing".into(),
        hypotheses: vec![
            hypothesis("no_shared_slot", Answer::Value(0.0)),
            hypothesis("shared_slot", Answer::Value(1.0)),
            hypothesis("observational_equivalence", Answer::Unidentifiable),
        ],
    }
}

/// Predict the edit on the declared parent, then execute both materializations
/// and their three edited children. `Trial::truth` comes from the physical run
/// or a pair of equal-function witnesses, not from the proposed numeric answer.
pub fn study(spec: &AttentionCase) -> Result<(AttentionReading, Vec<Trial>), String> {
    let group_size = spec.validate()?;
    let forecast = theory::predict(spec, group_size)?;
    let edit_question = Question {
        target: "physical_edit_delta".into(),
        hypotheses: vec![
            hypothesis("local_only", Answer::Value(forecast.local_only_delta)),
            hypothesis(
                "binding_transport",
                Answer::Value(forecast.binding_transport_delta),
            ),
        ],
    };
    let blind_question = output_only_question();
    let (common, shared, expanded) = executor::twins(spec, group_size)?;
    let shared_baseline = shared.run(&common, &spec.input)?;
    let expanded_baseline = expanded.run(&common, &spec.input)?;
    let baseline_max_abs_difference = shared_baseline.difference(&expanded_baseline)?;
    if baseline_max_abs_difference > spec.abs_tolerance {
        return Err(format!("copied-parent baseline output witness failed: max difference {baseline_max_abs_difference} exceeds {}", spec.abs_tolerance));
    }
    let shared_slot = shared.binding.head_to_slot[spec.edit_head];
    let expanded_slot = expanded.binding.head_to_slot[spec.edit_head];
    let parent = shared.binding.slot_to_parent[shared_slot];
    let copies: Vec<_> = expanded
        .binding
        .slot_to_parent
        .iter()
        .enumerate()
        .filter_map(|(slot, &source)| (source == parent).then_some(slot))
        .collect();
    let shared_edit = shared.edit(spec, &common, &shared_baseline, &[shared_slot])?;
    let single_copy_edit = expanded.edit(spec, &common, &expanded_baseline, &[expanded_slot])?;
    let synchronized_edit = expanded.edit(spec, &common, &expanded_baseline, &copies)?;
    let synchronized_max_abs_difference =
        shared_edit.forward.difference(&synchronized_edit.forward)?;
    let shared_minus_single_delta = math::finite(
        shared_edit.readout_delta - single_copy_edit.readout_delta,
        "shared minus local edit",
    )?;
    let observed_shared_secant = match shared_edit.writes.as_slice() {
        [w] if w.before == w.after => None,
        [w] => Some(math::finite(
            shared_edit.readout_delta / math::finite(w.after - w.before, "stored V step")?,
            "shared secant",
        )?),
        _ => return Err("shared physical edit did not perform exactly one write".into()),
    };
    let shared_bound_heads = shared.binding.users(shared_slot);
    let expanded_bound_heads = expanded.binding.users(expanded_slot);
    // Copying each K/V row leaves every logical Q,K,V (and hence every causal
    // output) equal on EVERY input. The measured traces check this instance;
    // finite agreement on the supplied sequence alone is not the proof.
    let answer = match (shared_bound_heads.len() > 1, expanded_bound_heads.len() > 1) {
        (false, false) => Answer::Value(0.0),
        (true, true) => Answer::Value(1.0),
        _ => Answer::Unidentifiable,
    };
    let trials = vec![
        Trial {
            question: edit_question,
            truth: Answer::Value(shared_edit.readout_delta),
        },
        Trial {
            question: blind_question,
            truth: answer,
        },
    ];
    Ok((
        AttentionReading {
            conditions: spec.clone(),
            group_size,
            shared_binding: shared.binding,
            expanded_binding: expanded.binding,
            shared_baseline,
            expanded_baseline,
            shared_edit,
            single_copy_edit,
            synchronized_edit,
            baseline_max_abs_difference,
            synchronized_max_abs_difference,
            shared_minus_single_delta,
            edits_distinguishable: shared_minus_single_delta.abs() > spec.abs_tolerance,
            forecast,
            observed_shared_secant,
            output_only_witness: OutputOnlyWitness {
                shared_bound_heads,
                expanded_bound_heads,
                answer,
            },
        },
        trials,
    ))
}

#[cfg(test)]
mod tests;
