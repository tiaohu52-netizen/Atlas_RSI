//! Immutable model versions backed by the same store as Atlas task results.

use std::collections::BTreeMap;

use atlas_core::{tensor::TensorRef, Digest};
use atlas_store::Store;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::edit::{
    evaluate_edit_program, matrix_digest, PreservationConstraint, RankOneTerm, WeightEdit,
    WeightEditRequest,
};
use crate::schema::SCHEMA_WEIGHT_EDIT_REQUEST;

mod payload;
pub mod safetensors;
pub use payload::{bf16_quantize, bf16_to_f32, read_tensor, write_tensor, WeightDtype};
use payload::{decode_tensor, encode_tensor};

pub const SCHEMA_MODEL_REF: &str = "atlas.model_ref/1";
pub const SCHEMA_MODEL_VERSION: &str = "atlas.model_version/1";
/// Address of a tensor in one stored model version.
pub const SCHEMA_MODEL_TENSOR_REF: &str = "atlas.model_tensor_ref/1";
/// Request to resolve a tensor key in a stored model version.
pub const SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST: &str = "atlas.model_tensor_address_request/1";
pub const SCHEMA_MODEL_EDIT_REQUEST: &str = "atlas.model_edit_request/2";
/// Stored inputs for replaying a version-bound edit.
pub const SCHEMA_MODEL_EDIT_PROGRAM: &str = "atlas.model_edit_program/1";
pub const SCHEMA_MODEL_EDIT_RESULT: &str = "atlas.model_edit_result/2";
/// Request to scale the applied edit of a stored child version.
pub const SCHEMA_MODEL_SCALE_EDIT_REQUEST: &str = "atlas.model_scale_edit_request/1";
/// Request to mutate the applied edit of a stored child version.
pub const SCHEMA_MODEL_MUTATE_REQUEST: &str = "atlas.model_mutate_request/1";
/// Request to recombine two applied edit programs sharing one parent.
pub const SCHEMA_MODEL_CROSSOVER_REQUEST: &str = "atlas.model_crossover_request/1";
/// Report of every manifest from a version chain's root to its leaf.
pub const SCHEMA_MODEL_LINEAGE_REPORT: &str = "atlas.model_lineage_report/1";
pub const SCHEMA_MODEL_INPUT_ROWS: &str = "atlas.model_input_rows/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelRef {
    pub schema: String,
    /// Digest of the model manifest in the task's content-addressed store.
    pub digest: Digest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelVersion {
    pub schema: String,
    /// Backend-defined architecture and execution semantics.
    pub backend: String,
    pub configuration: Value,
    pub tensors: BTreeMap<String, TensorRef>,
    pub parent: Option<ModelRef>,
    pub edit: Option<AppliedEdit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelTensorRef {
    /// Identifies a TensorRef as an address in a specific model version.
    pub schema: String,
    /// Immutable model version that owns this address.
    pub model: ModelRef,
    /// Exact tensor metadata and content digest from the model manifest.
    pub tensor: TensorRef,
}

impl ModelVersion {
    pub fn save(&self, store: &Store) -> Result<ModelRef, ModelError> {
        Ok(ModelRef {
            schema: SCHEMA_MODEL_REF.into(),
            digest: store.put_json(self)?,
        })
    }

    pub fn load(store: &Store, reference: &ModelRef) -> Result<Self, ModelError> {
        if reference.schema != SCHEMA_MODEL_REF {
            return Err(ModelError::Invalid(format!(
                "expected {SCHEMA_MODEL_REF}, got {}",
                reference.schema
            )));
        }
        let model: Self = store.get_json(&reference.digest)?;
        if model.schema != SCHEMA_MODEL_VERSION {
            return Err(ModelError::Invalid(format!(
                "{} is not a model version",
                reference.digest.0
            )));
        }
        Ok(model)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelTensorAddressRequest {
    pub schema: String,
    pub key: String,
}

pub fn address_tensor(
    store: &Store,
    model: &ModelRef,
    request: &ModelTensorAddressRequest,
) -> Result<ModelTensorRef, ModelError> {
    if request.schema != SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_TENSOR_ADDRESS_REQUEST}, got {}",
            request.schema
        )));
    }
    let version = ModelVersion::load(store, model)?;
    let tensor = version
        .tensors
        .get(&request.key)
        .cloned()
        .ok_or_else(|| ModelError::Invalid(format!("model has no tensor {}", request.key)))?;
    Ok(ModelTensorRef {
        schema: SCHEMA_MODEL_TENSOR_REF.into(),
        model: model.clone(),
        tensor,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelEditRequest {
    pub schema: String,
    pub id: String,
    pub edits: Vec<WeightEdit>,
    #[serde(default)]
    pub preservation: Vec<PreservationConstraint>,
    pub drift_tolerance: f64,
    pub numeric_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelEditProgram {
    pub schema: String,
    pub target: ModelTensorRef,
    pub request: ModelEditRequest,
}

/// Request to derive a candidate by scaling the applied edit of a stored child.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelScaleEditRequest {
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

/// Lineage report: every manifest from the chain root to the requested version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelLineageReport {
    pub schema: String,
    /// Manifests ordered root first, requested version last.
    pub value: Vec<ModelVersion>,
}

/// Walk the parent chain of a version from the root to that version.
///
/// Content addressing proves the chain acyclic: a manifest's digest is the
/// hash of its own bytes, so no manifest can contain its own digest. Each
/// entry carries its full tensor map and edit receipt, giving the caller the
/// per-generation evidence without a separate query per ancestor.
///
/// The chain records what each edit actually modified ("apply-against").
/// Derived candidates replay a seed's program against the seed's parent, so
/// arms of a search are siblings of the seed and do not deepen this chain;
/// the generation sequence lives in search reports and task records.
pub fn model_lineage(store: &Store, version: &ModelRef) -> Result<ModelLineageReport, ModelError> {
    let mut chain = Vec::new();
    let mut cursor = version.clone();
    loop {
        let manifest = ModelVersion::load(store, &cursor)?;
        let Some(parent) = manifest.parent.clone() else {
            chain.push(manifest);
            break;
        };
        cursor = parent;
        chain.push(manifest);
    }
    chain.reverse();
    Ok(ModelLineageReport {
        schema: SCHEMA_MODEL_LINEAGE_REPORT.into(),
        value: chain,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MeasuredInputRow {
    pub id: String,
    pub tokens: Vec<usize>,
    /// Token position when this activation comes from a particular position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<usize>,
    pub value: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelInputRows {
    pub schema: String,
    pub model: ModelRef,
    pub tensor: TensorRef,
    pub rows: Vec<MeasuredInputRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MeasuredDrift {
    pub constraint: String,
    /// L2 norm of the actual stored update applied to each protected input row.
    pub value: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AppliedEdit {
    pub target: String,
    pub program: Digest,
    pub input_measurement: Option<Digest>,
    pub before: String,
    pub after: String,
    pub dtype: String,
    pub delta_frobenius: f64,
    pub protected_rows: Vec<MeasuredDrift>,
    pub drift_tolerance: f64,
    pub projected_within_tolerance: bool,
    pub within_tolerance: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelEditResult {
    pub schema: String,
    pub model: ModelRef,
    pub parent: ModelRef,
    /// Address used to edit the parent, not the corresponding address in the child.
    pub target: ModelTensorRef,
    pub edit: AppliedEdit,
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Store(#[from] atlas_store::StoreError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    NeedsBackend(String),
}

/// Derive a candidate and measure the update on the bytes a reader will actually load.
/// The receipt records whether the candidate meets the declared constraint.
pub fn edit_model(
    store: &Store,
    parent: &ModelRef,
    target: &ModelTensorRef,
    request: &ModelEditRequest,
    inputs: Option<&ModelInputRows>,
) -> Result<ModelEditResult, ModelError> {
    let planned = prepare_edit(store, parent, target, request, inputs)?;
    let tensor = store.put_bytes(&planned.bytes)?;
    if store.get_bytes(&tensor)? != planned.bytes {
        return Err(ModelError::Invalid(
            "saved tensor differs from the encoded edit".into(),
        ));
    }
    store.put_json(&planned.program)?;
    if let Some(inputs) = inputs {
        store.put_json(inputs)?;
    }
    let model = planned.version.save(store)?;
    Ok(ModelEditResult {
        schema: SCHEMA_MODEL_EDIT_RESULT.into(),
        model,
        parent: parent.clone(),
        target: planned.program.target,
        edit: planned.edit,
    })
}

/// Re-evaluate an edit against its stored inputs and compare the exact child bytes.
pub fn verify_edit(store: &Store, result: &ModelEditResult) -> Result<(), ModelError> {
    if result.schema != SCHEMA_MODEL_EDIT_RESULT {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_EDIT_RESULT}, got {}",
            result.schema
        )));
    }
    let program: ModelEditProgram = store.get_json(&result.edit.program)?;
    if program.schema != SCHEMA_MODEL_EDIT_PROGRAM {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_EDIT_PROGRAM}, got {}",
            program.schema
        )));
    }
    if program.target != result.target {
        return Err(ModelError::Invalid(
            "edit receipt target differs from the stored program".into(),
        ));
    }
    let inputs = result
        .edit
        .input_measurement
        .as_ref()
        .map(|digest| store.get_json(digest))
        .transpose()?;
    let planned = prepare_edit(
        store,
        &result.parent,
        &program.target,
        &program.request,
        inputs.as_ref(),
    )?;
    let actual = ModelVersion::load(store, &result.model)?;
    if planned.edit != result.edit
        || planned.version != actual
        || json_digest(&planned.version)? != result.model.digest
    {
        return Err(ModelError::Invalid(
            "edit receipt or child manifest differs from replay".into(),
        ));
    }
    if store.get_bytes(&Digest(planned.edit.after))? != planned.bytes {
        return Err(ModelError::Invalid(
            "child tensor bytes differ from replay".into(),
        ));
    }
    Ok(())
}

struct PlannedEdit {
    version: ModelVersion,
    edit: AppliedEdit,
    program: ModelEditProgram,
    bytes: Vec<u8>,
}

fn json_digest(value: &impl Serialize) -> Result<Digest, ModelError> {
    Ok(Digest(atlas_digest::sha256_hex(&serde_json::to_vec(
        value,
    )?)))
}

fn prepare_edit(
    store: &Store,
    parent: &ModelRef,
    target: &ModelTensorRef,
    request: &ModelEditRequest,
    inputs: Option<&ModelInputRows>,
) -> Result<PlannedEdit, ModelError> {
    if request.schema != SCHEMA_MODEL_EDIT_REQUEST {
        return Err(ModelError::Invalid(format!(
            "expected {SCHEMA_MODEL_EDIT_REQUEST}, got {}",
            request.schema
        )));
    }
    if target.schema != SCHEMA_MODEL_TENSOR_REF || &target.model != parent {
        return Err(ModelError::Invalid(
            "target tensor address does not identify the requested parent model".into(),
        ));
    }
    let mut version = ModelVersion::load(store, parent)?;
    let tensor = version
        .tensors
        .get(&target.tensor.key)
        .ok_or_else(|| ModelError::Invalid(format!("model has no tensor {}", target.tensor.key)))?;
    if tensor != &target.tensor {
        return Err(ModelError::Invalid(format!(
            "tensor address {} does not match the parent version's stored reference",
            target.tensor.key
        )));
    }
    let program = ModelEditProgram {
        schema: SCHEMA_MODEL_EDIT_PROGRAM.into(),
        target: target.clone(),
        request: request.clone(),
    };
    let [rows, cols] = tensor.shape.as_slice() else {
        return Err(ModelError::Invalid(format!(
            "{} must be a matrix for a low-rank edit",
            tensor.key
        )));
    };
    let dtype = WeightDtype::try_from(tensor.dtype.as_str())?;
    let before = read_tensor(store, tensor)?;
    let mut preservation = request.preservation.clone();
    if let Some(inputs) = inputs {
        if &inputs.model != parent || &inputs.tensor != tensor {
            return Err(ModelError::Invalid(
                "preserved activations must name this parent version and tensor".into(),
            ));
        }
        for row in &inputs.rows {
            if row.value.len() != *cols as usize {
                return Err(ModelError::Invalid(format!(
                    "activation {} does not match the width of {}",
                    row.id, tensor.key
                )));
            }
            preservation.push(PreservationConstraint {
                id: row.id.clone(),
                target: tensor.key.clone(),
                rows: row.value.clone(),
                row_count: 1,
                row_width: *cols as usize,
                provenance: None,
            });
        }
    }
    let calculation = WeightEditRequest {
        schema: SCHEMA_WEIGHT_EDIT_REQUEST.into(),
        id: request.id.clone(),
        target: tensor.key.clone(),
        parent_digest: matrix_digest(&before),
        parent_matrix: before.clone(),
        rows: *rows as usize,
        cols: *cols as usize,
        edits: request.edits.clone(),
        preservation,
        drift_tolerance: request.drift_tolerance,
        numeric_tolerance: request.numeric_tolerance,
    };
    let projected = evaluate_edit_program(&calculation)
        .map_err(|err| ModelError::Invalid(format!("{}: {}", err.kind, err.detail)))?;
    let (mut updated, bytes) = encode_tensor(
        &tensor.key,
        &tensor.frame,
        tensor.shape.clone(),
        dtype,
        &projected.result_matrix,
    )?;
    updated.unit = tensor.unit.clone();
    updated.meta = tensor.meta.clone();
    let after = decode_tensor(&updated, &bytes)?;
    let delta: Vec<f64> = after
        .iter()
        .zip(&before)
        .map(|(after, before)| after - before)
        .collect();
    let protected_rows: Vec<_> = calculation
        .preservation
        .iter()
        .map(|constraint| MeasuredDrift {
            constraint: constraint.id.clone(),
            value: constraint
                .rows
                .chunks_exact(calculation.cols)
                .map(|input| {
                    delta
                        .chunks_exact(calculation.cols)
                        .map(|row| row.iter().zip(input).map(|(dw, x)| dw * x).sum::<f64>())
                        .fold(0.0, f64::hypot)
                })
                .collect(),
        })
        .collect();
    let delta_frobenius = delta.into_iter().fold(0.0, f64::hypot);
    if !delta_frobenius.is_finite()
        || protected_rows
            .iter()
            .flat_map(|r| &r.value)
            .any(|v| !v.is_finite())
    {
        return Err(ModelError::Invalid(
            "stored edit drift is not finite".into(),
        ));
    }
    let edit = AppliedEdit {
        target: tensor.key.clone(),
        program: json_digest(&program)?,
        input_measurement: inputs.map(json_digest).transpose()?,
        before: tensor.digest.clone(),
        after: updated.digest.clone(),
        dtype: updated.dtype.clone(),
        delta_frobenius,
        within_tolerance: protected_rows
            .iter()
            .flat_map(|r| &r.value)
            .all(|v| *v <= request.drift_tolerance),
        protected_rows,
        drift_tolerance: request.drift_tolerance,
        projected_within_tolerance: projected.all_within_tolerance,
    };
    version.tensors.insert(target.tensor.key.clone(), updated);
    version.parent = Some(parent.clone());
    version.edit = Some(edit.clone());
    Ok(PlannedEdit {
        version,
        edit,
        program,
        bytes,
    })
}

#[cfg(test)]
mod tests;
