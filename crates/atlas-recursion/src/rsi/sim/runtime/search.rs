//! Declared candidate search over one stored edit lineage.
//!
//! One request derives every declared arm from the seed's applied edit
//! (alpha scaling or caller-declared mutation), then measures each candidate's
//! accepted-continuation fitness with the seed itself as the baseline. The
//! report records per-arm receipts, trajectories and failures as data; it
//! never selects a winner — adoption stays with the caller, exactly like the
//! rest of the model operations.

use atlas_store::Store;
use atlas_weights::model::{
    ModelEditResult, ModelError, ModelMutationDirective, ModelRef, ModelVersion,
    SCHEMA_MODEL_MUTATE_REQUEST, SCHEMA_MODEL_SCALE_EDIT_REQUEST,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::trajectory::{TrajectoryMeasurement, TrajectoryPanel, TrajectoryRequest};

/// Versioned identifier of a model search request.
pub const SCHEMA_MODEL_SEARCH_REQUEST: &str = "atlas.model_search_request/1";
/// Schema identifier written into every search report.
pub const SCHEMA_MODEL_SEARCH_REPORT: &str = "atlas.model_search_report/1";

/// One declared derivation of a candidate from the seed's applied edit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SearchDerivation {
    /// Multiply every alpha in the seed's program by the declared factor.
    Scale { #[doc = "Multiplier applied to every alpha in the seed program."] factor: f64 },
    /// Apply caller-declared mutation directives to the seed's program.
    Mutate {
        /// Mutation directives applied to the seed program; empty leaves it unchanged.
        #[serde(default)]
        mutations: Vec<ModelMutationDirective>,
    },
}

/// One candidate arm declared by the caller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchArm {
    /// Arm id; becomes the derived program id.
    pub id: String,
    /// How this arm's program is derived from the seed edit.
    pub derivation: SearchDerivation,
}

/// Declared candidate arms over one seed edit, measured on a shared fitness panel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSearchRequest {
    /// Request schema; must equal `SCHEMA_MODEL_SEARCH_REQUEST`.
    pub schema: String,
    /// Search id; recorded in the report.
    pub id: String,
    /// Child version carrying the applied edit every arm varies.
    pub seed: ModelRef,
    /// One arm per declared candidate; ids become the derived program ids.
    pub arms: Vec<SearchArm>,
    /// Fitness cases measured for every derived candidate and the seed.
    pub fitness: TrajectoryRequest,
}

/// Outcome of one arm: either receipt + fitness, or the failure as data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmSearchOutcome {
    /// Arm id this outcome belongs to.
    pub arm: String,
    /// Applied-edit receipt of the derived candidate; absent when derivation failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<ModelEditResult>,
    /// Fitness trajectory measured against the seed; absent when derivation or measurement failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<TrajectoryMeasurement>,
    /// Failure text carried as data; absent on success.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Where the search started and what it cost in seed forward passes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchProvenance {
    /// Seed version every arm derives from.
    pub seed: ModelRef,
    /// Backend identifier of the seed.
    pub backend: String,
    /// Actual seed decoder calls across this search, including any failed reference measurement.
    /// Older reports charged the seed per arm and omit the aggregate count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_forward_passes: Option<usize>,
}

/// Data-only report of one search round; adoption stays with the caller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSearchReport {
    /// Schema identifier of the report; fixed to `SCHEMA_MODEL_SEARCH_REPORT`.
    pub schema: String,
    /// One outcome per declared arm, in declared order.
    pub value: Vec<ArmSearchOutcome>,
    /// The seed version every trajectory is referenced against.
    pub reference: ModelRef,
    /// Measurement limitations stated instead of hidden.
    pub uncertainty: String,
    /// Seed identity and the aggregated seed forward-pass count.
    pub provenance: SearchProvenance,
}

/// Derive every declared arm from the seed edit and measure its fitness.
pub fn search_models(
    store: &Store,
    request: &ModelSearchRequest,
) -> Result<ModelSearchReport, ModelError> {
    if request.schema != SCHEMA_MODEL_SEARCH_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_SEARCH_REQUEST}, got {}",
            request.schema
        )));
    }
    let seed_version = ModelVersion::load(store, &request.seed)?;
    if seed_version.edit.is_none() {
        return Err(ModelError::Invalid(format!(
            "seed version {} carries no applied edit to search from",
            request.seed.digest.0
        )));
    }
    let backend = seed_version.backend.clone();
    let mut value = Vec::new();
    let mut panel = TrajectoryPanel::new(store, &request.fitness, Some(&request.seed));
    for arm in &request.arms {
        let derivation = match &arm.derivation {
            SearchDerivation::Scale { factor } => atlas_weights::model::scale_edit(
                store,
                &atlas_weights::model::ModelScaleEditRequest {
                    schema: SCHEMA_MODEL_SCALE_EDIT_REQUEST.into(),
                    id: arm.id.clone(),
                    source: request.seed.clone(),
                    factor: *factor,
                },
            ),
            SearchDerivation::Mutate { mutations } => atlas_weights::model::mutate_edit(
                store,
                &atlas_weights::model::ModelMutateRequest {
                    schema: SCHEMA_MODEL_MUTATE_REQUEST.into(),
                    id: arm.id.clone(),
                    source: request.seed.clone(),
                    mutations: mutations.clone(),
                },
            ),
        };
        let outcome = match derivation {
            Err(error) => ArmSearchOutcome {
                arm: arm.id.clone(),
                edit: None,
                trajectory: None,
                error: Some(error.to_string()),
            },
            Ok(edit) => match panel.measure(&edit.model) {
                Ok(trajectory) => ArmSearchOutcome {
                    arm: arm.id.clone(),
                    edit: Some(edit),
                    trajectory: Some(trajectory),
                    error: None,
                },
                Err(error) => ArmSearchOutcome {
                    arm: arm.id.clone(),
                    edit: Some(edit),
                    trajectory: None,
                    error: Some(error.to_string()),
                },
            },
        };
        value.push(outcome);
    }
    Ok(ModelSearchReport {
        schema: SCHEMA_MODEL_SEARCH_REPORT.into(),
        value,
        reference: request.seed.clone(),
        uncertainty: "Finite declared continuations on one immutable seed and fitness panel. Per-arm baseline_forward_passes records new seed calls; the search provenance counts all seed calls. Numerical error is unestimated."
            .into(),
        provenance: SearchProvenance {
            seed: request.seed.clone(),
            backend,
            baseline_forward_passes: Some(panel.baseline_forwards),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::sim::runtime::{
        create, measure_trajectory, DecoderConfig, ModelConfig, ModelCreateRequest,
    };
    use atlas_weights::edit::{RankOneTerm, WeightEdit};
    use atlas_weights::model::{
        address_tensor, edit_model, ModelEditRequest, ModelTensorAddressRequest,
        SCHEMA_MODEL_EDIT_REQUEST, SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST,
    };
    use serde_json::json;

    #[test]
    fn search_derives_declared_arms_and_measures_fitness_against_the_seed() {
        let root = std::env::temp_dir().join(format!("atlas-model-search-{}", std::process::id()));
        let store = Store::open(&root).unwrap();
        let created = create(
            &store,
            &ModelCreateRequest {
                schema: crate::rsi::sim::runtime::SCHEMA_MODEL_CREATE_REQUEST.into(),
                config: ModelConfig::Bf16Decoder(DecoderConfig {
                    seed: 19,
                    vocab: 3,
                    width: 3,
                    context: 5,
                    init_scale: 0.7,
                }),
            },
        )
        .unwrap();
        let target = address_tensor(
            &store,
            &created,
            &ModelTensorAddressRequest {
                schema: SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST.into(),
                key: "unembed".into(),
            },
        )
        .unwrap();
        let seed = edit_model(
            &store,
            &created,
            &target,
            &ModelEditRequest {
                schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
                id: "seed-edit".into(),
                edits: vec![WeightEdit {
                    id: "seed".into(),
                    target: "unembed".into(),
                    alpha: 0.5,
                    terms: vec![RankOneTerm {
                        coefficient: 1.0,
                        u: vec![0.0, 1.0, 0.0],
                        v: vec![1.0, 0.0, 0.0],
                    }],
                    actor: None,
                    reason: None,
                }],
                preservation: Vec::new(),
                drift_tolerance: 1.0,
                numeric_tolerance: 1e-12,
            },
            None,
        )
        .unwrap();
        let seed_edit_target = seed.target.clone();

        let fitness = TrajectoryRequest {
            schema: crate::rsi::sim::runtime::SCHEMA_MODEL_TRAJECTORY_REQUEST.into(),
            cases: vec![
                crate::rsi::sim::runtime::TrajectoryCase {
                    id: "old".into(),
                    prefix: vec![0],
                    accepted: vec![vec![0, 0], vec![0, 2]],
                },
                crate::rsi::sim::runtime::TrajectoryCase {
                    id: "new".into(),
                    prefix: vec![2],
                    accepted: vec![vec![1, 1], vec![1, 2]],
                },
            ],
        };
        // 父版本参照：α=0 臂位回退到父版本字节，先量好它再 move fitness。
        let parent_fitness = measure_trajectory(&store, &created, None, &fitness).unwrap();
        let report = search_models(
            &store,
            &ModelSearchRequest {
                schema: SCHEMA_MODEL_SEARCH_REQUEST.into(),
                id: "round-1".into(),
                seed: seed.model.clone(),
                arms: vec![
                    SearchArm {
                        id: "arm-scale".into(),
                        derivation: SearchDerivation::Scale { factor: 3.0 },
                    },
                    SearchArm {
                        id: "arm-mutate".into(),
                        derivation: SearchDerivation::Mutate {
                            mutations: vec![ModelMutationDirective {
                                edit_id: "seed".into(),
                                alpha_scale: Some(2.0),
                                term_additions: Vec::new(),
                            }],
                        },
                    },
                    SearchArm {
                        id: "arm-null".into(),
                        derivation: SearchDerivation::Scale { factor: 0.0 },
                    },
                ],
                fitness: fitness.clone(),
            },
        )
        .unwrap();
        assert_eq!(report.reference, seed.model);
        assert_eq!(report.value.len(), 3);
        assert!(
            report.value.iter().all(|outcome| outcome.error.is_none()),
            "{:?}",
            report.value
        );
        let mut total_seed_forwards = 0;
        for outcome in &report.value {
            let trajectory = outcome.trajectory.as_ref().unwrap();
            assert_eq!(trajectory.reference.as_ref(), Some(&seed.model));
            let independent = measure_trajectory(
                &store,
                &outcome.edit.as_ref().unwrap().model,
                Some(&seed.model),
                &fitness,
            )
            .unwrap();
            assert_eq!(trajectory.value, independent.value);
            assert_eq!(
                trajectory.provenance.forward_passes,
                independent.provenance.forward_passes
            );
            total_seed_forwards += trajectory.provenance.baseline_forward_passes.unwrap();
        }
        assert_eq!(
            total_seed_forwards, parent_fitness.provenance.forward_passes,
            "all candidates share the same seed and case panel"
        );
        assert_eq!(
            report.provenance.baseline_forward_passes,
            Some(total_seed_forwards)
        );

        // A failed derivation has no model to compare; the baseline remains unmeasured.
        let bad = search_models(
            &store,
            &ModelSearchRequest {
                schema: SCHEMA_MODEL_SEARCH_REQUEST.into(),
                id: "reject-before-fitness".into(),
                seed: seed.model.clone(),
                arms: vec![SearchArm {
                    id: "unknown".into(),
                    derivation: SearchDerivation::Mutate {
                        mutations: vec![ModelMutationDirective {
                            edit_id: "absent".into(),
                            alpha_scale: Some(2.),
                            term_additions: vec![],
                        }],
                    },
                }],
                fitness: fitness.clone(),
            },
        )
        .unwrap();
        assert!(bad.value[0].error.is_some() && bad.value[0].trajectory.is_none());
        assert_eq!(bad.provenance.baseline_forward_passes, Some(0));

        // A different panel on the same immutable seed must obtain its own observations.
        let other = search_models(
            &store,
            &ModelSearchRequest {
                schema: SCHEMA_MODEL_SEARCH_REQUEST.into(),
                id: "another-panel".into(),
                seed: seed.model.clone(),
                arms: vec![SearchArm {
                    id: "control".into(),
                    derivation: SearchDerivation::Scale { factor: 0. },
                }],
                fitness: TrajectoryRequest {
                    schema: fitness.schema.clone(),
                    cases: vec![fitness.cases[0].clone()],
                },
            },
        )
        .unwrap();
        assert_eq!(other.provenance.baseline_forward_passes, Some(2));
        assert_eq!(other.value[0].trajectory.as_ref().unwrap().value.len(), 1);
        // α=0 零候选抵消种子编辑，落盘字节回到父版本：适应度必须等于父版本
        // 的轨迹，并不同于以种子为参照的基线质量。
        let null = report
            .value
            .iter()
            .find(|outcome| outcome.arm == "arm-null")
            .unwrap();
        let null_trajectory = null.trajectory.as_ref().unwrap();
        for (row, baseline_row) in null_trajectory.value.iter().enumerate() {
            let baseline = baseline_row.baseline.as_ref().unwrap();
            assert_eq!(
                baseline_row.observed.accepted_mass,
                parent_fitness.value[row].observed.accepted_mass,
                "row {row}"
            );
            assert_eq!(
                baseline_row.observed.continuations,
                parent_fitness.value[row].observed.continuations,
                "row {row}"
            );
            assert_ne!(
                baseline_row.observed.accepted_mass, baseline.accepted_mass,
                "row {row}"
            );
        }
        // 可行臂位是种子的兄弟候选：同一基因程序对父版本重放，回执可重放。
        for arm in ["arm-scale", "arm-mutate"] {
            let outcome = report
                .value
                .iter()
                .find(|outcome| outcome.arm == arm)
                .unwrap();
            let edit = outcome.edit.as_ref().unwrap();
            assert_eq!(edit.parent, created);
            assert_eq!(edit.target, seed_edit_target);
            atlas_weights::model::verify_edit(&store, edit).unwrap();
        }
        // 无编辑的种子不能作为搜索起点。
        let plain = atlas_weights::model::ModelVersion {
            schema: atlas_weights::model::SCHEMA_MODEL_VERSION.into(),
            backend: "fixture".into(),
            configuration: json!(null),
            tensors: Default::default(),
            parent: None,
            edit: None,
        }
        .save(&store)
        .unwrap();
        let error = search_models(
            &store,
            &ModelSearchRequest {
                schema: SCHEMA_MODEL_SEARCH_REQUEST.into(),
                id: "round-2".into(),
                seed: plain,
                arms: Vec::new(),
                fitness: crate::rsi::sim::runtime::TrajectoryRequest {
                    schema: crate::rsi::sim::runtime::SCHEMA_MODEL_TRAJECTORY_REQUEST.into(),
                    cases: Vec::new(),
                },
            },
        )
        .unwrap_err();
        assert!(matches!(error, ModelError::Invalid(_)), "{error}");

        std::fs::remove_dir_all(root).unwrap();
    }
}
