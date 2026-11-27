//! Algebraic commitments from the case alone. Predict the gate regions at the intermediate
//! state, not any final forward or four-arm residual. All forecasts are made before observation.

use super::{
    finite, Answer, Hypothesis, Question, RoutingCase, RoutingFactors, REROUTE_TARGET,
    SCHEMA_ROUTING_FACTORS,
};

fn hypothesis(theory: &str, estimate: f64) -> Hypothesis {
    Hypothesis {
        theory: theory.into(),
        // Losing a forecast to overflow need not discard a finite measured outcome.
        prediction: if estimate.is_finite() {
            Answer::Value(estimate)
        } else {
            Answer::Abstain
        },
    }
}

/// Project only the public gate premises of this two-call model. No executor, final
/// output, interaction arithmetic, theory selection or answer is part of this port.
pub fn routing_factors(s: &RoutingCase) -> Result<RoutingFactors, String> {
    s.validate()?;
    let x = s.input;
    let w = s.shared_weight;
    let d = s.weight_delta;
    let first = s.expert_weights[usize::from(x >= s.threshold)];
    let h0 = finite((w + first) * x, "baseline gate forecast")?;
    let h1 = finite(((w + d) + first) * x, "edited gate forecast")?;
    Ok(RoutingFactors {
        schema: SCHEMA_ROUTING_FACTORS.into(),
        subject: s.condition_digest()?,
        edited_state: h1,
        base_expert_weight: s.expert_weights[usize::from(h0 >= s.threshold)],
        edited_expert_weight: s.expert_weights[usize::from(h1 >= s.threshold)],
    })
}

pub(super) fn questions(s: &RoutingCase) -> Result<(Question, Question), String> {
    let factors = routing_factors(s)?;
    let (x, w, d) = (s.input, s.shared_weight, s.weight_delta);
    let h1 = factors.edited_state;
    let base_expert = factors.base_expert_weight;
    let edited_expert = factors.edited_expert_weight;

    // h1-h0 = x*d. Holding the second route costs one gain; releasing it adds
    // h1*(e_new-e_base). Only physical binding transports d to the second call.
    let reroute = h1 * (edited_expert - base_expert);
    let first_only = (x * d) * (w + base_expert) + reroute;
    let both = first_only + h1 * d;
    Ok((
        Question {
            target: "physical_edit_delta".into(),
            hypotheses: vec![
                hypothesis("local_only", first_only),
                hypothesis("binding_transport", both),
            ],
        },
        Question {
            target: REROUTE_TARGET.into(),
            hypotheses: vec![
                hypothesis("additive", 0.0),
                hypothesis("gate_transport", reroute),
            ],
        },
    ))
}
