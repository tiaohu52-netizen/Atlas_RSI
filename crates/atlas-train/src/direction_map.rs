//! Raw-state direction maps with Rust-owned matrix and cosine arithmetic.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;
use std::fs;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{
    aggregate_status, EvidenceRef, MeasuredInput, TrainReceipt, TrainState,
    SCHEMA_TRAIN_DIRECTION_MAP, SCHEMA_TRAIN_DIRECTION_MAP_REQUEST,
};

/// Direction estimator identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DirectionEstimator {
    /// Row-wise mean of wrong-minus-human state differences.
    MeanWrongMinusHuman,
}

/// Raw little-endian matrix dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RawMatrixDtype {
    /// Little-endian IEEE-754 f32.
    F32,
    /// Little-endian IEEE-754 f64.
    F64,
}

impl RawMatrixDtype {
    fn byte_width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Inline or file-backed raw state matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MatrixInput {
    /// Inline row-major matrix for small inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Vec<Vec<f64>>>,
    /// Raw little-endian matrix file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Declared `[rows, columns]` shape for a file-backed matrix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<[usize; 2]>,
    /// Declared raw file dtype.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<RawMatrixDtype>,
    /// Measurement provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<EvidenceRef>,
    /// Backend expected to supply the matrix when it is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

impl MatrixInput {
    /// Construct an inline matrix input.
    pub fn inline(input: MeasuredInput<Vec<Vec<f64>>>) -> Self {
        Self {
            value: input.value,
            path: None,
            shape: None,
            dtype: None,
            source: input.source,
            backend: input.backend,
        }
    }

    /// State implied by the input container.
    pub fn state(&self) -> TrainState {
        if self.value.is_some() || self.path.is_some() {
            TrainState::Ready
        } else if self.backend.is_some() {
            TrainState::NeedsBackend
        } else {
            TrainState::Missing
        }
    }

    /// Reason for an absent matrix.
    pub fn reason(&self) -> Option<String> {
        match (&self.value, &self.path, &self.backend) {
            (None, None, Some(backend)) => Some(format!("matrix requires backend `{backend}`")),
            (None, None, None) => Some("matrix was not supplied".into()),
            _ => None,
        }
    }

    /// Source identity declared by the input manifest.
    pub fn provenance(&self) -> Option<EvidenceRef> {
        self.source.clone().or_else(|| {
            self.path.as_ref().map(|path| EvidenceRef {
                source: path.clone(),
                digest: None,
            })
        })
    }

    fn load(&self) -> Result<LoadedMatrix, String> {
        match (&self.value, &self.path) {
            (Some(_), Some(_)) => Err("supply either an inline matrix or a file path, not both".into()),
            (None, None) => Err(self.reason().unwrap_or_else(|| "matrix was not supplied".into())),
            (Some(rows), None) => {
                matrix_value(rows)?;
                Ok(LoadedMatrix {
                    value: rows.clone(),
                    source: self.source.clone(),
                })
            }
            (None, Some(path)) => {
                let shape = self.shape.ok_or_else(|| "file-backed matrix requires shape [rows, cols]".to_string())?;
                let dtype = self.dtype.ok_or_else(|| "file-backed matrix requires dtype".to_string())?;
                if shape[0] == 0 || shape[1] == 0 {
                    return Err("file-backed matrix shape must be nonempty".into());
                }
                let count = shape[0].checked_mul(shape[1]).ok_or_else(|| "matrix shape overflows usize".to_string())?;
                let expected = count.checked_mul(dtype.byte_width()).ok_or_else(|| "matrix byte size overflows usize".to_string())?;
                let bytes = fs::read(path).map_err(|error| format!("cannot read matrix file `{path}`: {error}"))?;
                if bytes.len() != expected {
                    return Err(format!(
                        "matrix file `{path}` has {} bytes; shape and dtype require {expected}",
                        bytes.len()
                    ));
                }
                let digest = atlas_digest::sha256_prefixed(&bytes);
                if let Some(expected_digest) = self.source.as_ref().and_then(|source| source.digest.as_deref()) {
                    if expected_digest != digest {
                        return Err(format!("matrix file `{path}` content digest does not match source provenance"));
                    }
                }
                let mut data = Vec::with_capacity(count);
                match dtype {
                    RawMatrixDtype::F32 => {
                        for chunk in bytes.chunks_exact(4) {
                            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64);
                        }
                    }
                    RawMatrixDtype::F64 => {
                        for chunk in bytes.chunks_exact(8) {
                            data.push(f64::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                                chunk[4], chunk[5], chunk[6], chunk[7],
                            ]));
                        }
                    }
                }
                if data.iter().any(|value| !value.is_finite()) {
                    return Err(format!("matrix file `{path}` contains non-finite values"));
                }
                let value = data.chunks_exact(shape[1]).map(|row| row.to_vec()).collect();
                let source = self.source.clone().map(|mut source| {
                    if source.digest.is_none() {
                        source.digest = Some(digest.clone());
                    }
                    source
                }).or_else(|| Some(EvidenceRef {
                    source: path.clone(),
                    digest: Some(digest),
                }));
                Ok(LoadedMatrix { value, source })
            }
        }
    }
}

struct LoadedMatrix {
    value: Vec<Vec<f64>>,
    source: Option<EvidenceRef>,
}

/// One chapter or layer with raw human and wrong state matrices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionGroup {
    /// Stable chapter or layer identity.
    pub id: String,
    /// Raw human state matrix in row-major order.
    pub human: MatrixInput,
    /// Raw wrong state matrix in the same row and column order.
    pub wrong: MatrixInput,
}

/// Request for a raw-state direction map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionMapRequest {
    /// Ordered chapter or layer groups.
    pub groups: Vec<DirectionGroup>,
    /// Explicit direction estimator.
    pub estimator: DirectionEstimator,
    /// Unit label for state differences.
    pub unit: String,
}

/// One group's direction and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDirection {
    /// Group identity.
    pub id: String,
    /// Mean wrong-minus-human direction when determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<Vec<f64>>,
    /// Group state.
    pub status: TrainState,
    /// Group reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Human-state provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub human_source: Option<EvidenceRef>,
    /// Wrong-state provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrong_source: Option<EvidenceRef>,
}

/// One pairwise direction cosine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairwiseCosine {
    /// Left group id.
    pub left: String,
    /// Right group id.
    pub right: String,
    /// Cosine when determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Pair state.
    pub status: TrainState,
    /// Pair reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Alignment of one group direction to the corpus mean direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionAlignment {
    /// Group id.
    pub id: String,
    /// Cosine to the corpus mean when determined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Alignment state.
    pub status: TrainState,
    /// Alignment reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Direction-map result with raw-math provenance and explicit gaps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionMapResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Estimator used for each direction.
    pub estimator: DirectionEstimator,
    /// Unit label for state differences.
    pub unit: String,
    /// Number of observed group directions.
    pub n_observed: usize,
    /// Number of missing or undetermined group directions.
    pub n_missing: usize,
    /// Mean human-wrong direction across observed groups.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_human_wrong_direction: Option<Vec<f64>>,
    /// Mean of all pairwise direction cosines when every pair is defined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairwise_cosine_mean: Option<f64>,
    /// Minimum of all pairwise direction cosines when every pair is defined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairwise_cosine_min: Option<f64>,
    /// Per-group directions.
    pub directions: Vec<GroupDirection>,
    /// All pairwise cosines.
    pub pairwise: Vec<PairwiseCosine>,
    /// Per-group alignment to the corpus mean.
    pub alignments: Vec<DirectionAlignment>,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for DirectionMapResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Compute direction maps from caller-supplied raw state matrices.
pub fn evaluate_direction_map(request: &DirectionMapRequest) -> DirectionMapResult {
    let mut result = DirectionMapResult {
        schema: SCHEMA_TRAIN_DIRECTION_MAP.into(),
        status: TrainState::Ready,
        estimator: request.estimator,
        unit: request.unit.clone(),
        n_observed: 0,
        n_missing: 0,
        mean_human_wrong_direction: None,
        pairwise_cosine_mean: None,
        pairwise_cosine_min: None,
        directions: Vec::new(),
        pairwise: Vec::new(),
        alignments: Vec::new(),
        reason: None,
        receipt: TrainReceipt::new(
            "train.direction_map",
            SCHEMA_TRAIN_DIRECTION_MAP_REQUEST,
            SCHEMA_TRAIN_DIRECTION_MAP,
            request,
            vec![
                "train_mean_direction".into(),
                "train_mean_direction_matrix".into(),
                "slice_cos".into(),
            ],
            vec!["row_major_matrix_validation".into(), "pairwise_all_pairs".into()],
            json!({
                "estimator": request.estimator,
                "unit": request.unit,
                "n_requested": request.groups.len(),
            }),
            Vec::new(),
        ),
    };
    let mut ids = BTreeSet::new();
    for group in &request.groups {
        if !ids.insert(group.id.as_str()) {
            result.status = TrainState::Undetermined;
            result.reason = Some(format!("duplicate direction group id `{}`", group.id));
            result.receipt.input_sources = manifest_sources(&request.groups);
            seal(&mut result);
            return result;
        }
    }
    if request.groups.is_empty() {
        result.status = TrainState::Missing;
        result.reason = Some("no raw state groups were supplied".into());
        seal(&mut result);
        return result;
    }
    let mut directions = Vec::new();
    let mut states = Vec::new();
    for group in &request.groups {
        let reading = group_direction(group);
        result.receipt.input_sources.extend(reading.human_source.clone());
        result.receipt.input_sources.extend(reading.wrong_source.clone());
        if let Some(direction) = reading.direction.clone() {
            directions.push((group.id.clone(), direction));
        }
        states.push(reading.status);
        result.directions.push(reading);
    }
    result.n_observed = directions.len();
    result.n_missing = request.groups.len() - directions.len();
    if directions.is_empty() {
        result.status = aggregate_status(states);
        result.reason = Some("no group direction could be computed".into());
        seal(&mut result);
        return result;
    }
    let width = directions[0].1.len();
    if directions.iter().any(|(_, direction)| direction.len() != width) {
        result.status = TrainState::Undetermined;
        result.reason = Some("group directions have different coordinate widths".into());
        seal(&mut result);
        return result;
    }
    let matrix = atlas_formula::Value::Matrix {
        rows: directions.len(),
        cols: width,
        data: directions.iter().flat_map(|(_, direction)| direction.iter().copied()).collect(),
    };
    let corpus_mean = match atlas_compute::eval_vector("train_mean_direction_matrix", &[matrix]) {
        Ok(value) => value,
        Err(error) => {
            result.status = TrainState::Undetermined;
            result.reason = Some(error.to_string());
            seal(&mut result);
            return result;
        }
    };
    result.mean_human_wrong_direction = Some(corpus_mean.clone());
    for left in 0..directions.len() {
        for right in (left + 1)..directions.len() {
            let cosine = cosine_reading(&directions[left].1, &directions[right].1, "slice_cos");
            result.pairwise.push(PairwiseCosine {
                left: directions[left].0.clone(),
                right: directions[right].0.clone(),
                value: cosine.0,
                status: cosine.1,
                reason: cosine.2,
            });
        }
    }
    if result.pairwise.is_empty() {
        result.status = TrainState::Undetermined;
        result.reason = Some("pairwise cosine statistics require at least two group directions".into());
    } else if result.pairwise.iter().all(|pair| pair.status == TrainState::Ready) {
        let values = result.pairwise.iter().filter_map(|pair| pair.value).collect::<Vec<_>>();
        result.pairwise_cosine_mean = Some(values.iter().sum::<f64>() / values.len() as f64);
        result.pairwise_cosine_min = values.into_iter().reduce(f64::min);
    } else {
        result.status = TrainState::Undetermined;
        result.reason = Some("one or more pairwise cosines are undefined".into());
    }
    for (id, direction) in &directions {
        let cosine = cosine_reading(direction, &corpus_mean, "slice_cos");
        result.alignments.push(DirectionAlignment {
            id: id.clone(),
            value: cosine.0,
            status: cosine.1,
            reason: cosine.2,
        });
    }
    if result.alignments.iter().any(|alignment| alignment.status != TrainState::Ready) {
        result.status = TrainState::Undetermined;
        result.reason = Some("one or more corpus-mean alignments are undefined".into());
    } else if result.status == TrainState::Ready {
        result.status = aggregate_status(states);
        if result.status != TrainState::Ready {
            result.reason = Some("direction map uses observed groups; missing groups remain explicit".into());
        }
    }
    seal(&mut result);
    result
}

fn manifest_sources(groups: &[DirectionGroup]) -> Vec<EvidenceRef> {
    groups.iter().flat_map(|group| {
        group.human.provenance().into_iter().chain(group.wrong.provenance())
    }).collect()
}

fn group_direction(group: &DirectionGroup) -> GroupDirection {
    let mut status = aggregate_status([group.human.state(), group.wrong.state()]);
    let mut reasons = [group.human.reason(), group.wrong.reason()].into_iter().flatten().collect::<Vec<_>>();
    let human = match group.human.load() {
        Ok(value) => value,
        Err(reason) => {
            reasons.push(format!("human: {reason}"));
            status = TrainState::Undetermined;
            return group_gap(group, status, reasons);
        }
    };
    let wrong = match group.wrong.load() {
        Ok(value) => value,
        Err(reason) => {
            reasons.push(format!("wrong: {reason}"));
            status = TrainState::Undetermined;
            return group_gap(group, status, reasons);
        }
    };
    if human.value.len() != wrong.value.len() || human.value[0].len() != wrong.value[0].len() {
        status = TrainState::Undetermined;
        reasons.push("human and wrong matrices must have the same shape".into());
        return GroupDirection {
            id: group.id.clone(), direction: None, status,
            reason: Some(reasons.join("; ")),
            human_source: human.source, wrong_source: wrong.source,
        };
    }
    let human_matrix = match matrix_value(&human.value) {
        Ok(value) => value,
        Err(reason) => {
            status = TrainState::Undetermined;
            reasons.push(format!("human: {reason}"));
            return GroupDirection {
                id: group.id.clone(), direction: None, status,
                reason: Some(reasons.join("; ")),
                human_source: human.source, wrong_source: wrong.source,
            };
        }
    };
    let wrong_matrix = match matrix_value(&wrong.value) {
        Ok(value) => value,
        Err(reason) => {
            status = TrainState::Undetermined;
            reasons.push(format!("wrong: {reason}"));
            return GroupDirection {
                id: group.id.clone(), direction: None, status,
                reason: Some(reasons.join("; ")),
                human_source: human.source, wrong_source: wrong.source,
            };
        }
    };
    let direction = match atlas_compute::eval_vector("train_mean_direction", &[human_matrix, wrong_matrix]) {
        Ok(value) => Some(value),
        Err(error) => {
            status = TrainState::Undetermined;
            reasons.push(error.to_string());
            None
        }
    };
    GroupDirection {
        id: group.id.clone(), direction, status,
        reason: (!reasons.is_empty()).then(|| reasons.join("; ")),
        human_source: human.source, wrong_source: wrong.source,
    }
}

fn group_gap(group: &DirectionGroup, status: TrainState, reasons: Vec<String>) -> GroupDirection {
    GroupDirection {
        id: group.id.clone(),
        direction: None,
        status,
        reason: (!reasons.is_empty()).then(|| reasons.join("; ")),
        human_source: group.human.provenance(),
        wrong_source: group.wrong.provenance(),
    }
}

fn matrix_value(rows: &[Vec<f64>]) -> Result<atlas_formula::Value, String> {
    if rows.is_empty() || rows[0].is_empty() {
        return Err("matrix must be nonempty".into());
    }
    let cols = rows[0].len();
    if rows.iter().any(|row| row.len() != cols) {
        return Err("matrix must be rectangular".into());
    }
    if rows.iter().flatten().any(|value| !value.is_finite()) {
        return Err("matrix must contain only finite values".into());
    }
    Ok(atlas_formula::Value::Matrix {
        rows: rows.len(),
        cols,
        data: rows.iter().flatten().copied().collect(),
    })
}

fn cosine_reading(left: &[f64], right: &[f64], formula: &str) -> (Option<f64>, TrainState, Option<String>) {
    match atlas_compute::eval_finite_scalar(
        formula,
        &[
            atlas_formula::Value::Vector(left.to_vec()),
            atlas_formula::Value::Vector(right.to_vec()),
        ],
    ) {
        Ok(value) => (Some(value), TrainState::Ready, None),
        Err(error) => (None, TrainState::Undetermined, Some(error.to_string())),
    }
}
