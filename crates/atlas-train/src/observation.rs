//! Paired-observation reading shared by chapter and inference operations.

use crate::{aggregate_status, EvidenceRef, PairedObservation, TrainState};

pub(crate) struct DeltaReading {
    pub delta: Option<f64>,
    pub status: TrainState,
    pub reason: Option<String>,
}

pub(crate) fn read_delta(observation: &PairedObservation) -> DeltaReading {
    let mut reasons = Vec::new();
    for (label, input) in [("baseline", &observation.baseline), ("arm", &observation.arm)] {
        if let Some(reason) = input.reason() {
            reasons.push(format!("{label}: {reason}"));
        }
        if input.value.is_some_and(|value| !value.is_finite()) {
            reasons.push(format!("{label}: measurement is not finite"));
        }
    }
    let mut status = aggregate_status([observation.baseline.state(), observation.arm.state()]);
    if observation.baseline.value.is_some_and(|value| !value.is_finite())
        || observation.arm.value.is_some_and(|value| !value.is_finite())
    {
        status = TrainState::Undetermined;
    }
    let delta = match (observation.baseline.value, observation.arm.value) {
        (Some(baseline), Some(arm)) if baseline.is_finite() && arm.is_finite() => {
            let delta = arm - baseline;
            if delta.is_finite() {
                Some(delta)
            } else {
                status = TrainState::Undetermined;
                reasons.push("paired difference is not finite".into());
                None
            }
        }
        _ => None,
    };
    DeltaReading {
        delta,
        status,
        reason: (!reasons.is_empty()).then(|| reasons.join("; ")),
    }
}

pub(crate) fn sources(observation: &PairedObservation) -> Vec<EvidenceRef> {
    observation.baseline.source.clone().into_iter()
        .chain(observation.arm.source.clone())
        .collect()
}
