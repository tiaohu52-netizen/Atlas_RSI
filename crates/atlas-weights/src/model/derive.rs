//! 从已存编辑派生候选：缩放、变异与交叉。
//!
//! 三者都不写新的「意图」：它们载入子版本收据里的编辑程序，按调用方声明的
//! 变换改写程序，再对子版本的父版本重放一次，得到与原始编辑同口径的漂移证据。
//! 是否采纳由调用方决定。

use atlas_store::Store;
use serde::{Deserialize, Serialize};

use crate::edit::{RankOneTerm, WeightEdit};

use super::{
    edit_model, ModelEditProgram, ModelEditRequest, ModelEditResult, ModelError, ModelInputRows,
    ModelRef, ModelVersion, SCHEMA_MODEL_CROSSOVER_REQUEST, SCHEMA_MODEL_EDIT_REQUEST,
    SCHEMA_MODEL_MUTATE_REQUEST, SCHEMA_MODEL_SCALE_EDIT_REQUEST,
};

/// Request to derive a candidate by scaling the applied edit of a stored child.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelScaleEditRequest {
    /// Contract identifier; the scale request schema.
    pub schema: String,
    /// New program id recorded in the derived receipt.
    pub id: String,
    /// Child version carrying the applied edit to scale.
    pub source: ModelRef,
    /// Multiplier on every edit's alpha; 0 is a legal null candidate, negative flips direction.
    pub factor: f64,
}

/// Derive a candidate by scaling the applied edit of a stored child version.
///
/// The stored program is loaded from the child receipt, every edit's alpha is
/// multiplied by the declared factor, and the scaled program is evaluated
/// against the child's own parent at the same bound tensor address. The
/// original input measurement (if any) is reused so drift certificates cover
/// the same protected rows. Nothing is written outside the content-addressed
/// store; the caller decides whether the derived candidate is adopted.
pub fn scale_edit(
    store: &Store,
    request: &ModelScaleEditRequest,
) -> Result<ModelEditResult, ModelError> {
    if request.schema != SCHEMA_MODEL_SCALE_EDIT_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_SCALE_EDIT_REQUEST}, got {}",
            request.schema
        )));
    }
    if !request.factor.is_finite() {
        return Err(ModelError::Invalid("scale factor must be finite".into()));
    }
    derive_from_stored(store, &request.id, &request.source, |mut edits| {
        for edit in &mut edits {
            edit.alpha *= request.factor;
        }
        Ok(edits)
    })
}

/// One declared transformation of a single edit inside a stored program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelMutationDirective {
    /// Edit id inside the stored program; must exist.
    pub edit_id: String,
    /// Multiplier applied to the edit's alpha; default 1 (unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_scale: Option<f64>,
    /// Additional rank-one terms appended to the edit's direction.
    #[serde(default)]
    pub term_additions: Vec<RankOneTerm>,
}

/// Request to derive a candidate by mutating the applied edit of a stored child.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelMutateRequest {
    /// Contract identifier; the mutate request schema.
    pub schema: String,
    /// New program id recorded in the derived receipt.
    pub id: String,
    /// Child version carrying the applied edit to mutate.
    pub source: ModelRef,
    /// Per-edit directives; edits without a directive pass through unchanged.
    pub mutations: Vec<ModelMutationDirective>,
}

/// Derive a candidate by mutating the applied edit of a stored child version.
///
/// Directives are caller-declared data: each names an existing edit and may
/// scale its alpha and/or append rank-one terms. Preservation rows from the
/// stored program still apply, so appended terms are projected onto the
/// orthogonal complement of the protected inputs exactly like the original
/// program. Unknown edit ids and non-finite scales are rejected; the caller
/// decides whether the derived candidate is adopted.
pub fn mutate_edit(
    store: &Store,
    request: &ModelMutateRequest,
) -> Result<ModelEditResult, ModelError> {
    if request.schema != SCHEMA_MODEL_MUTATE_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_MUTATE_REQUEST}, got {}",
            request.schema
        )));
    }
    for directive in &request.mutations {
        if let Some(scale) = directive.alpha_scale {
            if !scale.is_finite() {
                return Err(ModelError::Invalid(format!(
                    "mutation {} has a non-finite alpha_scale",
                    directive.edit_id
                )));
            }
        }
    }
    derive_from_stored(store, &request.id, &request.source, |edits| {
        let mut mutated = edits;
        for directive in &request.mutations {
            let edit = mutated
                .iter_mut()
                .find(|edit| edit.id == directive.edit_id)
                .ok_or_else(|| {
                    ModelError::Invalid(format!("stored program has no edit {}", directive.edit_id))
                })?;
            edit.alpha *= directive.alpha_scale.unwrap_or(1.0);
            edit.terms.extend(directive.term_additions.iter().cloned());
        }
        Ok(mutated)
    })
}

/// Shared derivation path for candidates built from a stored edit receipt.
fn derive_from_stored(
    store: &Store,
    id: &str,
    source: &ModelRef,
    transform: impl FnOnce(Vec<WeightEdit>) -> Result<Vec<WeightEdit>, ModelError>,
) -> Result<ModelEditResult, ModelError> {
    let (program, inputs) = load_applied_program(store, source)?;
    let derived = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: id.to_string(),
        edits: transform(program.request.edits.clone())?,
        preservation: program.request.preservation.clone(),
        drift_tolerance: program.request.drift_tolerance,
        numeric_tolerance: program.request.numeric_tolerance,
    };
    edit_model(
        store,
        &program.target.model,
        &program.target,
        &derived,
        inputs.as_ref(),
    )
}

/// Load the stored edit program bound to a child version, plus its input
/// measurement when the receipt recorded one. Validates that the child's
/// declared parent matches the program's bound version.
fn load_applied_program(
    store: &Store,
    source: &ModelRef,
) -> Result<(ModelEditProgram, Option<ModelInputRows>), ModelError> {
    let source_version = ModelVersion::load(store, source)?;
    let applied = source_version.edit.as_ref().ok_or_else(|| {
        ModelError::Invalid(format!(
            "version {} carries no applied edit to derive from",
            source.digest.0
        ))
    })?;
    let program: ModelEditProgram = store.get_json(&applied.program)?;
    let parent = program.target.model.clone();
    if source_version.parent.as_ref() != Some(&parent) {
        return Err(ModelError::Invalid(
            "stored edit program does not match the child's declared parent".into(),
        ));
    }
    let inputs: Option<ModelInputRows> = applied
        .input_measurement
        .as_ref()
        .map(|digest| store.get_json(digest))
        .transpose()?;
    Ok((program, inputs))
}


/// Request to recombine two applied edit programs that share one parent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelCrossoverRequest {
    /// Contract identifier; the crossover request schema.
    pub schema: String,
    /// New program id recorded in the derived receipt.
    pub id: String,
    /// Child providing the leading edits of the offspring program.
    pub first: ModelRef,
    /// Child providing the trailing edits of the offspring program.
    pub second: ModelRef,
    /// Offspring edits = `first.edits[..count]` ++ `second.edits[count..]`.
    pub first_count: usize,
}

/// Recombine two applied edit programs at a declared cut point.
///
/// Both sources must be children of the same parent version carrying edits on
/// the same bound tensor address. The offspring applies the first
/// `first_count` edits of `first`, then the remaining edits of `second`;
/// suffix genes were shaped on a different prefix, so the measured drift —
/// not the intent — decides whether the recombination is useful. Calibers,
/// preservation rows and the input measurement come from `first`. The caller
/// decides whether the derived candidate is adopted.
pub fn crossover_edit(
    store: &Store,
    request: &ModelCrossoverRequest,
) -> Result<ModelEditResult, ModelError> {
    if request.schema != SCHEMA_MODEL_CROSSOVER_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_CROSSOVER_REQUEST}, got {}",
            request.schema
        )));
    }
    let (first_program, inputs) = load_applied_program(store, &request.first)?;
    let (second_program, _) = load_applied_program(store, &request.second)?;
    if first_program.target != second_program.target {
        return Err(ModelError::Invalid(
            "crossover sources must carry edits on the same bound tensor address".into(),
        ));
    }
    if request.first_count > first_program.request.edits.len()
        || request.first_count > second_program.request.edits.len()
    {
        return Err(ModelError::Invalid(format!(
            "crossover cut {} exceeds one of the program edit counts ({} / {})",
            request.first_count,
            first_program.request.edits.len(),
            second_program.request.edits.len()
        )));
    }
    let mut edits = first_program.request.edits[..request.first_count].to_vec();
    edits.extend(
        second_program.request.edits[request.first_count..]
            .iter()
            .cloned(),
    );
    let offspring = ModelEditRequest {
        schema: SCHEMA_MODEL_EDIT_REQUEST.into(),
        id: request.id.clone(),
        edits,
        preservation: first_program.request.preservation.clone(),
        drift_tolerance: first_program.request.drift_tolerance,
        numeric_tolerance: first_program.request.numeric_tolerance,
    };
    edit_model(
        store,
        &first_program.target.model,
        &first_program.target,
        &offspring,
        inputs.as_ref(),
    )
}

