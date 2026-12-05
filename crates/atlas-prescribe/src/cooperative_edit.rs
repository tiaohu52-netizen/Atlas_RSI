//! Materialize a bounded, position-addressed editing study from the same frozen
//! reference artifacts used by training audits. Only fit chapters generate fit targets.

use atlas_core::cooperative_edit::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::ideal::{self, IdealArtifact};
use crate::ideal_traj::{self, acceptable::SuccessorIndex, IdealTrajectoryArtifact};
use crate::ngram::{build_model, NgramModel};
use crate::stream::TokenStreamArtifact;

/// Schema of the reference-to-study assembly recipe.
pub const SCHEMA_COOPERATIVE_EDIT_RECIPE: &str = "atlas.cooperative_edit_recipe/1";

/// All model coordinates, data selection and acceptance budgets come from the caller.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditRecipe {
    /// Contract identifier naming the edit recipe document.
    pub schema: String,
    /// Caller-assigned recipe identity, carried into the search receipts the recipe produces.
    pub id: String,
    /// Identifier of the source stream the cases index into, as the caller named it.
    pub source: String,
    /// Model regions the edit may touch; each region names one parameter range.
    pub regions: Vec<EditRegion>,
    /// Cases that define the acceptance targets and their relative weights.
    pub cases: Vec<RecipeCase>,
    /// Search settings: optimizer, step budget and candidate policy for this recipe.
    pub search: EditSearch,
    /// Acceptance thresholds applied to every candidate before it can be adopted.
    pub policy: EditPolicy,
    /// Forward and backward passes the search may spend.
    pub budget: EditBudget,
}

/// Chapter is zero-based within the fingerprinted stream. Position names the last input,
/// so the first target is at position + 1.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeCase {
    /// Case identity, unique within the recipe and used in receipts and reports.
    pub id: String,
    /// Data split this case belongs to: fit builds the direction or protection subspace, validation selects candidates, audit evaluates the fixed selection on independent observations.
    pub split: CaseSplit,
    /// Behavioral role of this case: goal improves the target behavior, retain bounds regressions on the pre-edit model.
    pub role: CaseRole,
    /// Local population whose regression is bounded; cases in one group are audited together.
    pub group: String,
    /// Weight of this case in the aggregate acceptance score; unitless and relative to the other cases.
    pub weight: f64,
    /// Zero-based chapter index inside the fingerprinted source stream.
    pub chapter: usize,
    /// Token position of the last input in this chapter; the first target sits at position plus one.
    pub position: usize,
    /// What this case measures against: observed tokens, a declared event, or an ideal trajectory.
    pub target: CaseTarget,
}

/// A trajectory event or a target distribution; these have distinct losses.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CaseTarget {
    /// Use the actual next tokens from this chapter.
    Observed {
        /// 从该章取用的实际下一 token 个数。
        length: usize,
    },
    /// A caller-specified, finite prefix-free event. Measured against the full model vocabulary.
    Declared {
        /// 调用方声明的有限前缀无关事件，每个事件是一串词表内 token id。
        continuations: Vec<Vec<u32>>,
    },
    /// Recover the frozen, data-defined acceptable next-token set.
    IdealTrajectory,
    /// Use empirical ideal-model scores, normalized over the seen tokens in that set.
    IdealDistribution,
}

struct ReferenceEvents {
    successors: SuccessorIndex,
    model: NgramModel,
    threshold: f64,
    cap: usize,
    vocab: usize,
}

impl ReferenceEvents {
    fn target(
        &self,
        case: &RecipeCase,
        chapter: &[u32],
        next: usize,
    ) -> Result<(Vec<Vec<u64>>, Option<Vec<f64>>), String> {
        let (events, weights) = match &case.target {
            CaseTarget::Observed { length } => {
                let stop = next.checked_add(*length).ok_or("target length overflow")?;
                let sequence = chapter
                    .get(next..stop)
                    .filter(|s| !s.is_empty())
                    .ok_or("observed continuation outside chapter")?;
                (vec![sequence.to_vec()], None)
            }
            CaseTarget::Declared { continuations } => (continuations.clone(), None),
            CaseTarget::IdealTrajectory | CaseTarget::IdealDistribution => {
                if case.split == CaseSplit::Fit {
                    return Err("frozen ideal references are evaluation-only".into());
                }
                let observed = *chapter
                    .get(next)
                    .ok_or("no observed next token for the frozen acceptable set")?;
                let (_, _, tokens) =
                    self.successors
                        .at(&chapter[..next], observed, self.threshold, self.cap);
                let weights = if matches!(case.target, CaseTarget::IdealDistribution) {
                    let mut weights: Vec<_> = tokens
                        .iter()
                        .map(|&token| {
                            if self.model.token_count(token) > 0 {
                                self.model.probability(chapter, next, token, self.vocab)
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let total: f64 = weights.iter().sum();
                    if !total.is_finite() || total <= 0.0 {
                        return Err("ideal model has no seen-token support on this event".into());
                    }
                    for w in &mut weights {
                        *w /= total;
                    }
                    Some(weights)
                } else {
                    None
                };
                (
                    tokens.into_iter().map(|token| vec![token]).collect(),
                    weights,
                )
            }
        };
        if events.is_empty()
            || events
                .iter()
                .any(|v| v.is_empty() || v.iter().any(|&k| k as usize >= self.vocab))
        {
            return Err("empty or out-of-vocabulary continuation".into());
        }
        let mut ordered: Vec<_> = events.iter().collect();
        ordered.sort_unstable();
        if ordered.windows(2).any(|pair| pair[1].starts_with(pair[0])) {
            return Err("accepted trajectories must be distinct and prefix-free".into());
        }
        Ok((
            events
                .into_iter()
                .map(|v| v.into_iter().map(u64::from).collect())
                .collect(),
            weights,
        ))
    }
}

/// Assemble from the actual token stream and frozen contracts. No model is loaded or edited.
pub fn materialize(
    recipe: &EditRecipe,
    stream: &TokenStreamArtifact,
    ideal: &IdealArtifact,
    trajectory: &IdealTrajectoryArtifact,
) -> Result<CooperativeStudy, String> {
    if recipe.schema != SCHEMA_COOPERATIVE_EDIT_RECIPE
        || recipe.id.trim().is_empty()
        || recipe.source.trim().is_empty()
        || recipe.cases.is_empty()
        || recipe.regions.is_empty()
    {
        return Err("a study needs its recipe schema, identity, source, regions and data".into());
    }
    stream.verify_bytes()?;
    ideal::validate(ideal)?;
    ideal_traj::validate(trajectory)?;
    ideal_traj::validate_against_ideal(trajectory, ideal)?;
    let corpus = &ideal.corpus;
    let split_end = corpus
        .train_chapters
        .checked_add(corpus.holdout_chapters)
        .ok_or("chapter count overflow")?;
    if ideal.digest.is_empty()
        || trajectory.digest.is_empty()
        || ideal.frozen.manifest_digest.is_empty()
        || trajectory.frozen.manifest_digest.is_empty()
        || !ideal.frozen.read_only
        || !trajectory.frozen.read_only
        || ideal.frozen.used_in_loss
        || trajectory.frozen.used_in_loss
        || !ideal.frozen.frozen_at_t0
        || !trajectory.frozen.frozen_at_t0
        || corpus.stream_sha256 != stream.sha256
        || corpus.vocab_size != stream.vocab_size
        || trajectory.corpus.vocab_size != stream.vocab_size
        || corpus.n_chapters != stream.chapters.len()
        || trajectory.corpus.n_chapters != stream.chapters.len()
        || split_end > corpus.n_chapters
        || ideal.manifest.discount != crate::BACKOFF_DISCOUNT
        || ideal.manifest.add_smoothing != crate::ADD_SMOOTHING
        || !trajectory.manifest.include_observed
        || trajectory.acceptable.status != "built"
    {
        return Err(
            "frozen reference identity, split or construction does not match the supplied stream"
                .into(),
        );
    }
    let train = &stream.chapters[..corpus.train_chapters];
    let reference = ReferenceEvents {
        successors: SuccessorIndex::new(train, trajectory.manifest.order),
        model: build_model(train, ideal.manifest.order),
        threshold: trajectory.manifest.threshold,
        cap: trajectory.manifest.cap,
        vocab: stream.vocab_size,
    };
    let mut ids = BTreeSet::new();
    let mut partitions = BTreeMap::new();
    let mut cases = Vec::with_capacity(recipe.cases.len());
    for case in &recipe.cases {
        if case.id.trim().is_empty()
            || !ids.insert(&case.id)
            || case.group.trim().is_empty()
            || !case.weight.is_finite()
            || case.weight <= 0.0
        {
            return Err(format!("invalid case identity or weight: {}", case.id));
        }
        if case.chapter >= split_end
            || (case.split == CaseSplit::Fit) != (case.chapter < corpus.train_chapters)
            || partitions
                .insert(case.chapter, case.split)
                .is_some_and(|prior| prior != case.split)
        {
            return Err(format!("{} crosses frozen corpus partitions", case.id));
        }
        let chapter = &stream.chapters[case.chapter];
        let next = case
            .position
            .checked_add(1)
            .filter(|&p| p <= chapter.len())
            .ok_or_else(|| format!("{}: context position outside chapter", case.id))?;
        let (accepted, reference_weights) = reference
            .target(case, chapter, next)
            .map_err(|e| format!("{}: {e}", case.id))?;
        cases.push(EditCase {
            id: case.id.clone(),
            split: case.split,
            role: case.role,
            group: case.group.clone(),
            input_ids: chapter[..next].iter().map(|&t| u64::from(t)).collect(),
            position: case.position,
            accepted,
            reference_weights,
            weight: case.weight,
        });
    }
    Ok(CooperativeStudy {
        schema: SCHEMA_COOPERATIVE_EDIT_STUDY.into(),
        id: recipe.id.clone(),
        source: recipe.source.clone(),
        regions: recipe.regions.clone(),
        cases,
        search: recipe.search.clone(),
        policy: recipe.policy.clone(),
        budget: recipe.budget.clone(),
        lineage: None,
        origin_revision: None,
        references: Some(StudyReferences {
            model: ideal.base.model_id.clone(),
            base_model_digest: ideal.base.weight_hash.clone(),
            tokenizer_id: corpus.tokenizer_id.clone(),
            corpus_id: corpus.id.clone(),
            corpus_fingerprint: corpus.fingerprint.clone(),
            stream_sha256: stream.sha256.clone(),
            ideal_digest: ideal.digest.clone(),
            ideal_traj_digest: trajectory.digest.clone(),
        }),
    })
}

#[cfg(test)]
mod tests;
