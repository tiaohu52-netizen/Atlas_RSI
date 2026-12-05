//! 编辑执行与复算校验。
//!
//! 一次编辑从请求开始：先校验目标地址确实指向父版本的同一份张量，
//! 再把编辑程序投影到受保护行的正交补、编码成存储字节、写出收据。
//! 收据记录前后摘要与漂移测量，verify_edit 用同一条路径重算并逐字节比对。

use atlas_core::{tensor::TensorRef, Digest};
use atlas_store::Store;
use serde::{Deserialize, Serialize};

use crate::edit::{
    evaluate_edit_program, matrix_digest, PreservationConstraint, WeightEdit,
    WeightEditRequest,
};
use crate::schema::SCHEMA_WEIGHT_EDIT_REQUEST;

use super::payload::{decode_tensor, encode_tensor};
use super::{
    read_tensor, ModelError, ModelRef, ModelTensorRef, ModelVersion, WeightDtype,
    SCHEMA_MODEL_EDIT_PROGRAM, SCHEMA_MODEL_EDIT_REQUEST, SCHEMA_MODEL_EDIT_RESULT,
    SCHEMA_MODEL_TENSOR_REF,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Request that applies an ordered batch of low-rank edits to one tensor of a stored version.
pub struct ModelEditRequest {
    /// Contract identifier; the edit request schema this crate accepts.
    pub schema: String,
    /// Caller-assigned edit identity, recorded in the stored program and the receipt so a result can be traced back.
    pub id: String,
    /// Ordered low-rank edits applied to the target tensor; each edit carries its own identity and coefficients.
    pub edits: Vec<WeightEdit>,
    #[serde(default)]
    /// Constraints that must keep holding after the edit; each names protected input rows.
    pub preservation: Vec<PreservationConstraint>,
    /// Largest permitted activation drift on protected rows, in the units of the measured activations.
    pub drift_tolerance: f64,
    /// Absolute tolerance used when comparing expected and stored values.
    pub numeric_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Stored, replayable inputs of an applied edit: the target address and the exact edit request.
pub struct ModelEditProgram {
    /// Contract identifier; the stored program schema.
    pub schema: String,
    /// Address of the tensor the program edits inside its parent version.
    pub target: ModelTensorRef,
    /// The exact edit request that was applied, kept so the result can be replayed.
    pub request: ModelEditRequest,
}


#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// One measured activation row used to certify that an edit does not move protected inputs.
pub struct MeasuredInputRow {
    /// Caller-supplied row identity; it becomes the constraint id the drift measurement is reported under.
    pub id: String,
    /// Token ids of this row in the model's vocabulary coordinates.
    pub tokens: Vec<usize>,
    /// Token position when this activation comes from a particular position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<usize>,
    /// Measured activation vector; its length must equal the tensor width for the row to be accepted.
    pub value: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Measured activation rows bound to one stored model version and one tensor.
pub struct ModelInputRows {
    /// Contract identifier; measured rows are rejected unless they carry their own schema.
    pub schema: String,
    /// Version the rows were measured on; an edit must target this same parent.
    pub model: ModelRef,
    /// Tensor the rows were measured at; an edit must target this same tensor.
    pub tensor: TensorRef,
    /// Measured rows; each is projected onto the update to bound its drift.
    pub rows: Vec<MeasuredInputRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Measured drift of one protected constraint under one edit.
pub struct MeasuredDrift {
    /// Constraint identity the measurement belongs to, copied from the request.
    pub constraint: String,
    /// L2 norm of the actual stored update applied to each protected input row.
    pub value: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Receipt of the update actually written for one edit request.
pub struct AppliedEdit {
    /// Tensor key the receipt refers to.
    pub target: String,
    /// Content digest of the stored edit program that produced this update.
    pub program: Digest,
    /// Digest of the measured input rows used for drift checks; absent when none were supplied.
    pub input_measurement: Option<Digest>,
    /// Digest of the stored tensor bytes before the edit.
    pub before: String,
    /// Digest of the stored tensor bytes after the edit.
    pub after: String,
    /// Storage dtype of the written tensor.
    pub dtype: String,
    /// Frobenius norm of the applied update, computed from the decoded before and after values.
    pub delta_frobenius: f64,
    /// Per-constraint drift measurements over the protected input rows.
    pub protected_rows: Vec<MeasuredDrift>,
    /// Tolerance the measured drift was compared against.
    pub drift_tolerance: f64,
    /// Whether the projected update satisfied the declared drift bound before it was written.
    pub projected_within_tolerance: bool,
    /// Whether the drift measured on the stored bytes stays within the tolerance.
    pub within_tolerance: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Receipt binding the child version to its parent and to the update that produced it.
pub struct ModelEditResult {
    /// Contract identifier; the edit result schema.
    pub schema: String,
    /// Child version produced by the edit.
    pub model: ModelRef,
    /// Version the edit was applied to.
    pub parent: ModelRef,
    /// Address used to edit the parent, not the corresponding address in the child.
    pub target: ModelTensorRef,
    /// The applied update receipt, with the before and after digests of the target tensor.
    pub edit: AppliedEdit,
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

