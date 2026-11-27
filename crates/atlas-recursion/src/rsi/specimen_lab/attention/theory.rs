//! Pre-execution prediction for scalar token features. Factor the score as
//! x_i * (x_t <Wq_h, Wk_g> / sqrt(d)). Thus the complete vector K cache can
//! be replaced on PAPER by a one-column matrix of token features. The built-in
//! `attn` normalizes this matrix; no V activation, model or forward path is used.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::math::{attn_row, dot, finite};
use super::AttentionCase;

/// Analytic prediction for one causal row. Gradients are with respect to the
/// continuous *stored* V coefficients before any new storage rounding, not to
/// a rounding operator. Scores are V-independent and the readout is linear,
/// so a finite stored step equals the exact-real derivative times that step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EditForecast {
    /// The two numerical hypotheses change one or all of these sibling copies.
    pub bound_heads: Vec<usize>,
    /// Per-head causal probabilities from the factorized Q/K form, [head][key position].
    pub probabilities: Vec<Vec<f64>>,
    /// mu_h = sum_i alpha_hi x_i, before any V/output projection.
    pub weighted_inputs: Vec<f64>,
    /// Actual step expected after adding the requested delta to the stored coefficient.
    pub stored_step: f64,
    /// Predicted unprojected head-coordinate deltas for one expanded copy.
    pub local_head_delta: Vec<f64>,
    /// Predicted unprojected head-coordinate deltas for the shared or synchronized edit.
    pub bound_head_delta: Vec<f64>,
    /// d readout / d V[h,c] for each *independent* expanded head at the specified position.
    pub copy_gradients: Vec<f64>,
    /// Sum over the bound siblings only; unrelated parent groups do not participate.
    pub copy_gradient_sum: f64,
    /// Parent-slot pullback, accumulated by input position from the output covector.
    pub shared_gradient: f64,
    /// shared_gradient minus copy_gradient_sum (possibly f64 reduction-order roundoff).
    pub gradient_residual: f64,
    /// Predicted delta if only the selected logical head responds.
    pub local_only_delta: f64,
    /// Predicted delta if every head bound to the selected parent slot responds.
    pub binding_transport_delta: f64,
}

pub(super) fn predict(s: &AttentionCase, group_size: usize) -> Result<EditForecast, String> {
    let prefix = &s.input[..=s.position];
    let selected_group = s.edit_head / group_size;
    let dtype = s.parameter_dtype;
    let before = dtype.store(s.value[selected_group][s.edit_coordinate])?;
    let stored_step = finite(
        dtype.store(before + s.edit_delta)? - before,
        "predicted stored V step",
    )?;
    let bound_heads: Vec<_> = (0..s.query.len())
        .filter(|h| h / group_size == selected_group)
        .collect();

    let mut probabilities = Vec::with_capacity(s.query.len());
    let mut weighted_inputs = Vec::with_capacity(s.query.len());
    let mut readout_coefficients = Vec::with_capacity(s.query.len());
    let mut copy_gradients = Vec::with_capacity(s.query.len());
    let mut local_head_delta = Vec::with_capacity(s.query.len());
    let mut bound_head_delta = Vec::with_capacity(s.query.len());
    for (h, row) in s.query.iter().enumerate() {
        let q: Vec<_> = row
            .iter()
            .map(|&v| dtype.store(v))
            .collect::<Result<_, _>>()?;
        let k: Vec<_> = s.key[h / group_size]
            .iter()
            .map(|&v| dtype.store(v))
            .collect::<Result<_, _>>()?;
        let slope = dot(&q, &k, "factorized Q/K dot")? / (q.len() as f64).sqrt();
        let query = finite(s.input[s.position] * slope, "factorized query")?;
        let alpha = attn_row(vec![query], prefix, prefix.len())
            .map_err(|e| format!("analytic prefix, head {h}: {e}"))?;
        let mu = dot(&alpha, prefix, "analytic weighted token input")?;
        let output = dtype.store(s.readout[h][s.edit_coordinate])?;
        copy_gradients.push(finite(mu * output, "expanded V gradient")?);
        let bound_delta = if h / group_size == selected_group {
            finite(stored_step * mu, "bound head prediction")?
        } else {
            0.0
        };
        local_head_delta.push(if h == s.edit_head { bound_delta } else { 0.0 });
        bound_head_delta.push(bound_delta);
        weighted_inputs.push(mu);
        readout_coefficients.push(output);
        probabilities.push(alpha);
    }
    // Different contractions of the Jacobian: the parent path reduces head
    // covectors at each source token BEFORE applying dV_i/dw = x_i. The copy
    // path reduces tokens inside each independent head BEFORE summing siblings.
    let mut shared_gradient = 0.0;
    for (i, &x) in prefix.iter().enumerate() {
        let adjoint = finite(
            bound_heads
                .iter()
                .map(|&h| readout_coefficients[h] * probabilities[h][i])
                .sum(),
            "V adjoint at token",
        )?;
        shared_gradient += x * adjoint;
    }
    let shared_gradient = finite(shared_gradient, "shared V gradient")?;
    let copy_gradient_sum = finite(
        bound_heads.iter().map(|&h| copy_gradients[h]).sum(),
        "sibling V gradient sum",
    )?;
    let local_only_delta = finite(
        copy_gradients[s.edit_head] * stored_step,
        "local-only readout prediction",
    )?;
    let binding_transport_delta =
        finite(shared_gradient * stored_step, "bound readout prediction")?;
    let gradient_residual = finite(shared_gradient - copy_gradient_sum, "V pullback residual")?;
    Ok(EditForecast {
        bound_heads,
        probabilities,
        weighted_inputs,
        stored_step,
        local_head_delta,
        bound_head_delta,
        copy_gradients,
        copy_gradient_sum,
        shared_gradient,
        gradient_residual,
        local_only_delta,
        binding_transport_delta,
    })
}
