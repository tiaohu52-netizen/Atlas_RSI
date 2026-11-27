//! Evaluate finite acceptance sets from actual autoregressive prefix probabilities.

use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

use atlas_store::Store;
use atlas_weights::model::{ModelError, ModelRef};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{decoder::Decoder, load, NativeModel};

pub const SCHEMA_MODEL_TRAJECTORY_REQUEST: &str = "atlas.model_trajectory_request/1";
pub const SCHEMA_MODEL_TRAJECTORY: &str = "atlas.model_trajectory/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryRequest {
    pub schema: String,
    pub cases: Vec<TrajectoryCase>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryCase {
    pub id: String,
    pub prefix: Vec<usize>,
    /// Accepted continuations constitute a prefix-free set. Repetitions count once.
    pub accepted: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryMeasurement {
    pub schema: String,
    pub value: Vec<CaseProbability>,
    pub reference: Option<ModelRef>,
    pub provenance: TrajectoryProvenance,
    pub uncertainty: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryProvenance {
    pub model: ModelRef,
    pub backend: String,
    pub forward_passes: usize,
    pub baseline_forward_passes: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CaseProbability {
    pub case: TrajectoryCase,
    pub observed: TrajectoryProbability,
    pub baseline: Option<TrajectoryProbability>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryProbability {
    pub accepted_mass: f64,
    /// Log mass remains informative if `accepted_mass` underflows.
    pub log_accepted_mass: Option<f64>,
    pub continuations: Vec<ContinuationProbability>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContinuationProbability {
    pub tokens: Vec<usize>,
    pub log_probability: f64,
    pub conditional_on_acceptance: f64,
}

pub fn measure_trajectory(
    store: &Store,
    reference: &ModelRef,
    baseline: Option<&ModelRef>,
    request: &TrajectoryRequest,
) -> Result<TrajectoryMeasurement, ModelError> {
    TrajectoryPanel::new(store, request, baseline).measure(reference)
}

struct BaselineReadings {
    vocab: usize,
    probabilities: Vec<TrajectoryProbability>,
}

/// The immutable seed, store and fitness panel cannot change for the lifetime of this cache.
/// Only small case outcomes are retained; seed weights and per-prefix logits are released.
pub(super) struct TrajectoryPanel<'a> {
    store: &'a Store,
    request: &'a TrajectoryRequest,
    baseline: Option<&'a ModelRef>,
    saved: Option<BaselineReadings>,
    baseline_error: Option<String>,
    pub(super) baseline_forwards: usize,
}

impl<'a> TrajectoryPanel<'a> {
    pub(super) fn new(
        store: &'a Store,
        request: &'a TrajectoryRequest,
        baseline: Option<&'a ModelRef>,
    ) -> Self {
        Self {
            store,
            request,
            baseline,
            saved: None,
            baseline_error: None,
            baseline_forwards: 0,
        }
    }

    fn prepare_reference(&mut self, vocab: usize) -> Result<(), ModelError> {
        let Some(reference) = self.baseline else {
            return Ok(());
        };
        if let Some(cached) = &self.saved {
            return compare_vocab(vocab, cached.vocab);
        }
        if let Some(error) = &self.baseline_error {
            return Err(ModelError::Invalid(error.clone()));
        }
        let (_, model) = load(self.store, reference)?;
        let NativeModel::Decoder(model) = model else {
            return Err(ModelError::Invalid(
                "trajectory comparison requires the same token vocabulary".into(),
            ));
        };
        compare_vocab(vocab, model.vocab())?;
        let mut source = Evaluator::new(&model);
        let observations = source.panel(self.request);
        self.baseline_forwards += source.calls;
        match observations {
            Ok(probabilities) => {
                self.saved = Some(BaselineReadings {
                    vocab,
                    probabilities,
                });
                Ok(())
            }
            Err(error) => {
                self.baseline_error = Some(error.to_string());
                Err(error)
            }
        }
    }

    pub(super) fn measure(
        &mut self,
        reference: &ModelRef,
    ) -> Result<TrajectoryMeasurement, ModelError> {
        let (version, model) = load(self.store, reference)?;
        let NativeModel::Decoder(model) = model else {
            return Err(ModelError::NeedsBackend(format!(
                "{} has no autoregressive forward",
                version.backend
            )));
        };
        let mut current = Evaluator::new(&model);
        let observed = current.panel(self.request)?;
        let forward_passes = current.calls;
        let vocab = model.vocab();
        drop(current);
        drop(model);

        let before = self.baseline_forwards;
        self.prepare_reference(vocab)?;
        let value = self
            .request
            .cases
            .iter()
            .zip(observed)
            .enumerate()
            .map(|(i, (case, observed))| CaseProbability {
                case: case.clone(),
                observed,
                baseline: self.saved.as_ref().map(|b| b.probabilities[i].clone()),
            })
            .collect();
        Ok(TrajectoryMeasurement {
            schema: SCHEMA_MODEL_TRAJECTORY.into(),
            value,
            reference: self.baseline.cloned(),
            provenance: TrajectoryProvenance {
                model: reference.clone(),
                backend: version.backend,
                forward_passes,
                baseline_forward_passes: self.baseline.map(|_| self.baseline_forwards - before),
            },
            uncertainty:
                "full enumeration of declared continuations; numerical error not estimated".into(),
        })
    }
}

fn compare_vocab(observed: usize, reference: usize) -> Result<(), ModelError> {
    if observed == reference {
        Ok(())
    } else {
        Err(ModelError::Invalid(
            "trajectory comparison requires the same token vocabulary".into(),
        ))
    }
}

struct Evaluator<'a> {
    model: &'a Decoder,
    prefixes: BTreeMap<Vec<usize>, Vec<f64>>,
    calls: usize,
}

impl<'a> Evaluator<'a> {
    fn new(model: &'a Decoder) -> Self {
        Self {
            model,
            prefixes: BTreeMap::new(),
            calls: 0,
        }
    }

    fn panel(
        &mut self,
        request: &TrajectoryRequest,
    ) -> Result<Vec<TrajectoryProbability>, ModelError> {
        request
            .cases
            .iter()
            .map(|case| {
                let choices: Vec<_> = case
                    .accepted
                    .iter()
                    .map(Vec::as_slice)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                if choices.windows(2).any(|pair| pair[1].starts_with(pair[0])) {
                    return Err(ModelError::Invalid(format!(
                        "{} has overlapping accepted continuations",
                        case.id
                    )));
                }
                self.probability(&case.prefix, &choices)
            })
            .collect()
    }

    fn probability(
        &mut self,
        prefix: &[usize],
        choices: &[&[usize]],
    ) -> Result<TrajectoryProbability, ModelError> {
        let log_probabilities = choices
            .iter()
            .map(|tokens| {
                let mut context = prefix.to_vec();
                let mut likelihood = 0.0;
                for &token in *tokens {
                    let log_probs = match self.prefixes.entry(context.clone()) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            self.calls += 1;
                            let mut logits = self.model.logits(&context)?;
                            let normalizer = log_sum_exp(&logits);
                            for value in &mut logits {
                                *value -= normalizer;
                            }
                            entry.insert(logits)
                        }
                    };
                    likelihood += log_probs.get(token).ok_or_else(|| {
                        ModelError::Invalid(format!(
                            "accepted token {token} is outside the decoder vocabulary"
                        ))
                    })?;
                    context.push(token);
                }
                Ok(likelihood)
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        if log_probabilities.is_empty() {
            return Ok(TrajectoryProbability {
                accepted_mass: 0.0,
                log_accepted_mass: None,
                continuations: Vec::new(),
            });
        }
        let log_mass = log_sum_exp(&log_probabilities);
        let continuations = choices
            .iter()
            .zip(log_probabilities)
            .map(|(tokens, log_probability)| ContinuationProbability {
                tokens: tokens.to_vec(),
                log_probability,
                conditional_on_acceptance: (log_probability - log_mass).exp(),
            })
            .collect();
        Ok(TrajectoryProbability {
            accepted_mass: log_mass.exp(),
            log_accepted_mass: Some(log_mass),
            continuations,
        })
    }
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    maximum
        + values
            .iter()
            .map(|value| (value - maximum).exp())
            .sum::<f64>()
            .ln()
}
