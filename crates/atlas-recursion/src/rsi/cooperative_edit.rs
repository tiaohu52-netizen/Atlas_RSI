//! Read-only numerical operations over measurements of a particular model and edit boundary.
//! The caller supplies the evidence; adoption remains a separate resident-model transaction.

mod decision;
mod direction;
mod interaction;
mod joint;
mod score;

pub use decision::{
    decide, Decision, DecisionCase, DecisionRequest, Phase, Trial, SCHEMA_DECISION,
    SCHEMA_DECISION_REQUEST,
};
pub use direction::{
    direction, Direction, DirectionRequest, DirectionStatus, SCHEMA_DIRECTION,
    SCHEMA_DIRECTION_REQUEST,
};
pub use interaction::{Interaction, InteractionGap};
pub use joint::{joint_step, JointRequest, JointResult, JOINT_REQUEST, JOINT_RESULT};
pub use score::CandidateScore;

fn formula(name: &str, inputs: &[atlas_formula::Value]) -> Result<atlas_formula::Value, String> {
    atlas_formula::library()
        .eval(name, inputs)
        .ok_or_else(|| format!("missing Atlas formula {name}"))?
        .map_err(|error| format!("{name}: {error}"))
}

#[cfg(test)]
mod tests;
