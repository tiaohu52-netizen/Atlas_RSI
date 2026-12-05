//! Evaluate finite acceptance sets from actual autoregressive prefix probabilities.

use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

use atlas_store::Store;
use atlas_weights::model::{ModelError, ModelRef};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{decoder::Decoder, load, NativeModel};

/// Versioned identifier of a trajectory request.
pub const SCHEMA_MODEL_TRAJECTORY_REQUEST: &str = "atlas.model_trajectory_request/1";
/// Schema identifier written into every trajectory measurement.
pub const SCHEMA_MODEL_TRAJECTORY: &str = "atlas.model_trajectory/1";

/// Declared acceptance panel: cases whose accepted continuations must be scored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryRequest {
    /// Version tag carried by the request.
    pub schema: String,
    /// Cases measured in order; each entry pairs a prefix with its accepted continuations.
    pub cases: Vec<TrajectoryCase>,
}

/// One prefix together with the accepted continuations to score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryCase {
    /// Case identifier; repeated in diagnostics and report correlation.
    pub id: String,
    /// Context tokens prepended before every accepted continuation.
    pub prefix: Vec<usize>,
    /// Accepted continuations constitute a prefix-free set. Repetitions count once.
    pub accepted: Vec<Vec<usize>>,
}

/// Measured continuation masses for one model, optionally beside a baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryMeasurement {
    /// Schema identifier of the measurement.
    pub schema: String,
    /// One entry per requested case, in request order.
    pub value: Vec<CaseProbability>,
    /// Baseline model that the `baseline` probabilities refer to; absent when none was supplied.
    pub reference: Option<ModelRef>,
    /// Which model ran and what each side cost in forward passes.
    pub provenance: TrajectoryProvenance,
    /// Stated measurement limitation of this backend.
    pub uncertainty: String,
}

/// Model identity plus forward-pass counts of a trajectory measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryProvenance {
    /// Reference to the measured model version.
    pub model: ModelRef,
    /// Backend identifier of that version.
    pub backend: String,
    /// Decoder forward passes spent on the measured model; one per distinct prefix.
    pub forward_passes: usize,
    /// Forward passes spent on the baseline during this measurement; absent when no baseline was supplied.
    pub baseline_forward_passes: Option<usize>,
}

/// Observed probabilities of one case, optionally beside its baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CaseProbability {
    /// The case as declared in the request.
    pub case: TrajectoryCase,
    /// Probabilities measured on the target model.
    pub observed: TrajectoryProbability,
    /// Probabilities measured on the baseline; present only when a baseline was supplied.
    pub baseline: Option<TrajectoryProbability>,
}

/// Mass of the accepted set and each continuation's share of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryProbability {
    /// Sum of the continuation probabilities; may underflow for long continuations.
    pub accepted_mass: f64,
    /// Log mass remains informative if `accepted_mass` underflows.
    pub log_accepted_mass: Option<f64>,
    /// One entry per accepted continuation, in sorted deduplicated order.
    pub continuations: Vec<ContinuationProbability>,
}

/// Probability of one accepted continuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContinuationProbability {
    /// Continuation tokens appended after the case prefix.
    pub tokens: Vec<usize>,
    /// Natural-log probability of the full continuation given the prefix.
    pub log_probability: f64,
    /// Share of this continuation inside the accepted set; sums to one across the set.
    pub conditional_on_acceptance: f64,
}

/// Enumerate the declared continuations of every case and score them against the reference.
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
