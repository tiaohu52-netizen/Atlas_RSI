//! Publishing decided contrast answers as addressable readouts.
//!
//! A fitted `scale` is an L2 derivation of registered measurements, so it can be
//! handed to `atlas.comparison/1` instead of being re-typed by hand. The identity
//! is built from the locators the input batch already declares globally — model
//! digest, corpus token-id digest, task objective, direction payload digests — so
//! two different models never collide on a package-local name, and a comparison
//! that needs a witness stays honest about it.

use std::collections::{BTreeMap, BTreeSet};
use atlas_compute::ValueIdentity;
use atlas_core::{Scope, Unit};

use super::super::{ResponseBatch, ResponseObservation};
use super::observation::ContrastObservation;
use super::{ContrastInput, ContrastOutcome, ContrastPair, ContrastReadout, ContrastSpec};

/// Estimator name of the through-origin amplitude fit.
///
/// Like the built-in slice ops, the estimator points at the rule that computes it.
pub const SCALE_ESTIMATOR: &str = "atlas.response_contrast.scale";

/// Condition locator: the execution facets this report carries.
///
/// Written as one fixed-order string so a hand-edited readout cannot quietly
/// claim a different protocol than the batch it came from.
pub(super) fn condition_locator(input: &ContrastInput) -> String {
    format!(
        "dtype={};device={};log_prob_dtype={};repeat_noise_scope={};negative_kl_policy={};seed={}",
        input.dtype,
        input.device,
        input.log_prob_dtype,
        input.repeat_noise_scope,
        input.negative_kl_policy,
        input.seed
    )
}

/// Pathway locator: the two frames whose response series were fitted together.
pub(super) fn pathway_locator(input: &ContrastInput) -> String {
    format!("{}→{}", input.frame_a, input.frame_b)
}

/// One fit is one readout, and only when the fit actually decided something.
///
/// An `undetermined` contrast has no answer to publish: its scale is arithmetic on
/// a single matched point at best, so emitting it as a claim would dress a gap up
/// as a measurement. Splits whose corpus the batch never registered are recorded
/// in `missing` instead of guessed.
pub(super) fn build_readouts(
    batch: &ResponseBatch,
    contrasts: &[ContrastPair],
    spec: &ContrastSpec,
    input: &ContrastInput,
    observation: &ContrastObservation,
    readout_observations: &mut BTreeMap<String, ContrastObservation>,
    missing: &mut Vec<String>,
) -> Vec<ContrastReadout> {
    let Some(quantity) = spec
        .readout_quantity
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    else {
        return Vec::new();
    };
    let condition = condition_locator(input);
    let pathway = pathway_locator(input);
    // 口径与身份分开携带：身份说「量的是什么」，口径说「在什么观测条件下」，
    // 出处说口径是见证还是声明。缺失字段保留 null，比较时才不会把「没给」当「相同」。
    let digest_of = |id: &str| {
        batch
            .directions
            .iter()
            .find(|direction| direction.id == id)
            .map(|direction| direction.digest.clone())
    };
    let mut out = Vec::new();
    for pair in contrasts {
        if pair.relation_outcome == ContrastOutcome::Undetermined {
            continue;
        }
        let Some(scale) = pair.scale.filter(|value| value.is_finite()) else {
            continue;
        };
        let Some(corpus) = batch
            .baselines
            .iter()
            .find(|baseline| baseline.split == pair.split)
            .map(|baseline| baseline.corpus.token_ids_digest.clone())
        else {
            missing.push(format!(
                "split `{}` registers no corpus digest; its scale is not published as a comparable readout",
                pair.split
            ));
            continue;
        };
        let (Some(direction_a), Some(direction_b)) =
            (digest_of(&pair.direction_a), digest_of(&pair.direction_b))
        else {
            missing.push(format!(
                "direction `{}` / `{}` registers no payload digest; this scale has no addressable variable",
                pair.direction_a, pair.direction_b
            ));
            continue;
        };
        let id = format!("scale.{}.{}.{:+}", pair.kind, pair.split, pair.sign);
        let selected = observation_for_pair(batch, pair);
        let actual = selected.as_ref().unwrap_or(observation);
        if let Some(selected) = selected.as_ref() {
            readout_observations.insert(id.clone(), selected.clone());
        }
        out.push(ContrastReadout {
            id,
            kind: pair.kind.clone(),
            split: pair.split.clone(),
            sign: pair.sign,
            field: "scale".to_string(),
            value: scale,
            identity: ValueIdentity {
                quantity: Some(quantity.to_string()),
                pathway: pathway.clone(),
                scope: Scope::from_name(&pair.split),
                // b ≈ s × a with both sides in the same metric unit: s is dimensionless.
                unit: Unit::Ratio,
                estimator: SCALE_ESTIMATOR.to_string(),
                model: Some(input.model_digest.clone()),
                corpus: Some(corpus),
                condition: Some(condition.clone()),
                variable: Some(format!("{direction_a}+{direction_b}")),
                task: Some(input.task_objective.clone()),
                frame: None,
            },
            measurement_context: actual.context_map(),
            context_origin: actual.origin,
        });
    }
    out
}

/// A fit uses both directions at each matched amplitude and their baselines.
/// Per-record metadata is a declaration; partial or inconsistent records do
/// not inherit a batch-wide declaration.
pub(super) fn observation_for_pair(batch: &ResponseBatch, pair: &ContrastPair) -> Option<ContrastObservation> {
    let records: Vec<_> = batch.measurements.iter().filter(|m| {
        m.split == pair.split && m.sign == Some(pair.sign)
            && ((m.space == pair.space_a && m.direction.as_deref() == Some(pair.direction_a.as_str()))
                || (m.space == pair.space_b && m.direction.as_deref() == Some(pair.direction_b.as_str())))
            && m.alpha.is_some_and(|a| pair.domain.iter().any(|d| d.to_bits() == a.to_bits()))
    }).collect();
    let baselines: BTreeSet<_> = records.iter().map(|m| m.baseline.as_str()).collect();
    let mut values: Vec<Option<&serde_json::Value>> = records.iter().map(|m| m.meta.get("observation")).collect();
    for id in baselines {
        values.push(batch.baselines.iter().find(|b| b.id == id).and_then(|b| b.meta.get("observation")));
    }
    if values.iter().all(|value| value.is_none()) {
        return None;
    }
    let first = values.first().and_then(|value| *value);
    let valid = first.filter(|first| values.iter().all(|value| *value == Some(*first)))
        .and_then(|value| serde_json::from_value::<ResponseObservation>(value.clone()).ok());
    Some(ContrastObservation::from_declared(valid.as_ref()))
}
