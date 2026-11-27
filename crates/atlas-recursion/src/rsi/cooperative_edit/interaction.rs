use super::decision::{scale_key, DecisionRequest};
use atlas_composition::{
    evaluate_interaction, CompositionArms, CompositionReading, SCHEMA_COMPOSITION_REQUEST,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Observed four-arm contrast in loss units, in the report's case order.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct Interaction {
    /// Combined trial identity.
    pub joint: String,
    /// First singleton control trial.
    pub first: String,
    /// Second singleton control trial.
    pub second: String,
    /// Region identities in joint trial order.
    pub regions: Vec<String>,
    /// Shared step size of the singleton and joint trials.
    pub scale: f64,
    /// Signed loss contrasts and their size relative to the declared tolerance.
    pub reading: CompositionReading,
}

/// An unidentifiable interaction and the missing comparison.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct InteractionGap {
    /// Observed joint trial.
    pub joint: String,
    /// Why its pair interaction cannot be isolated.
    pub reason: String,
}

pub(super) fn interaction_evidence(
    req: &DecisionRequest,
    digest: &str,
) -> Result<(Vec<Interaction>, Vec<InteractionGap>), String> {
    let singles: BTreeMap<_, _> = req
        .candidates
        .iter()
        .filter_map(|arm| match arm.regions.as_slice() {
            [region] => Some(((region.as_str(), scale_key(arm.scale)), arm)),
            _ => None,
        })
        .collect();
    let mut observations = Vec::new();
    let mut gaps = Vec::new();
    for joint in req.candidates.iter().filter(|arm| arm.regions.len() > 1) {
        let [a, b] = joint.regions.as_slice() else {
            gaps.push(InteractionGap {
                joint: joint.id.clone(),
                reason: "A higher-order trial does not isolate a two-region interaction.".into(),
            });
            continue;
        };
        let scale = scale_key(joint.scale);
        let (Some(first), Some(second)) = (
            singles.get(&(a.as_str(), scale)),
            singles.get(&(b.as_str(), scale)),
        ) else {
            gaps.push(InteractionGap {
                joint: joint.id.clone(),
                reason: "Missing one or both individual trials at the joint trial's scale.".into(),
            });
            continue;
        };
        // Local arm keys keep arbitrary caller IDs (including "base" and "+") unambiguous.
        let arms = CompositionArms {
            schema: SCHEMA_COMPOSITION_REQUEST.into(),
            subject: digest.into(),
            arms: BTreeMap::from([
                ("base".into(), req.baseline.clone()),
                ("a".into(), first.losses.clone()),
                ("b".into(), second.losses.clone()),
                ("a+b".into(), joint.losses.clone()),
            ]),
            arm_descriptors: BTreeMap::from([
                ("a".into(), first.id.clone()),
                ("b".into(), second.id.clone()),
                ("a+b".into(), joint.id.clone()),
            ]),
        };
        let reading = evaluate_interaction(&arms, ("a", "b"), req.policy.numeric_tolerance)?;
        if !reading.mean_abs_interaction.is_finite()
            || !reading.interaction.iter().all(|v| v.is_finite())
        {
            return Err(format!(
                "four-arm contrast for '{}' exceeds numerical range",
                joint.id
            ));
        }
        observations.push(Interaction {
            joint: joint.id.clone(),
            first: first.id.clone(),
            second: second.id.clone(),
            regions: joint.regions.clone(),
            scale: joint.scale,
            reading,
        });
    }
    Ok((observations, gaps))
}
