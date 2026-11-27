//! Explicit caller-supplied pruning diagnostics and candidate ranking.
//!
//! This module reports storage facts and score-based candidates only. It never
//! mutates weights or claims that storage statistics measure behavioral importance.
use serde::{Deserialize, Serialize};

#[cfg(feature = "schema")]
use schemars::JsonSchema;

/// Candidate ranking scope for a vector or row-major matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PruningScope {
    /// Rank all entries together.
    Global,
    /// Rank each matrix row independently (vectors form one group).
    Row,
    /// Rank each matrix column independently (vectors form one group).
    Column,
}

/// Caller-owned values for an explicit weight pruning analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PruningRequest {
    /// Input contract identifier.
    pub schema: String,
    /// Explicit operation kind.
    pub kind: String,
    /// Vector or row-major matrix values.
    pub weights: Vec<f64>,
    /// Number of rows (1 for a vector).
    pub rows: usize,
    /// Number of columns (1 for a vector).
    pub cols: usize,
    /// Optional input activation vector, one value per matrix column.
    #[serde(default)]
    pub activations: Option<Vec<f64>>,
    /// Optional elementwise gradient, same shape and order as `weights`.
    #[serde(default)]
    pub gradients: Option<Vec<f64>>,
    /// Candidate ranking partition.
    pub scope: PruningScope,
    /// Requested fraction of entries to report as candidates, in [0, 1].
    pub target_sparsity: f64,
}

/// A scalar metric with explicit availability and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PruningMetric {
    /// Stable metric name.
    pub name: String,
    /// Value, absent when required evidence is unavailable or undefined.
    pub value: Option<f64>,
    /// `ready`, `needs_backend`, `needs_activations`, or `needs_gradients`.
    pub status: String,
    /// Metric family, including `storage` for weight-only statistics.
    pub family: String,
}

/// One score for an explicitly supplied weight entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PruningScore {
    /// Score family/name.
    pub name: String,
    /// Score value, absent if required evidence is not supplied.
    pub value: Option<f64>,
    /// Availability state.
    pub status: String,
}

/// One entry proposed for pruning; this is a candidate, not an executed prune.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PruningCandidate {
    /// Flat row-major index into the caller's explicit weight vector.
    pub index: usize,
    /// Row coordinate.
    pub row: usize,
    /// Column coordinate.
    pub col: usize,
    /// Group identifier for the requested scope.
    pub group: usize,
    /// Scores used to compare this candidate.
    pub scores: Vec<PruningScore>,
}

/// Diagnostics and proposed entries, without changing or returning modified weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PruningResult {
    /// Output contract identifier.
    pub schema: String,
    /// Output kind.
    pub kind: String,
    /// Input dimensions.
    pub shape: [usize; 2],
    /// Target fraction echoed from the request.
    pub target_sparsity: f64,
    /// Storage-only statistics; these are not behavioral importance measures.
    pub storage_metrics: Vec<PruningMetric>,
    /// Score-level availability for activation- and gradient-dependent analyses.
    pub wanda_status: String,
    /// Score-level availability for gradient-dependent analyses.
    pub movement_status: String,
    /// Score-level availability for gradient-dependent analyses.
    pub fisher_status: String,
    /// Ranked candidate coordinates. No pruning is performed.
    pub candidates: Vec<PruningCandidate>,
}

/// Invalid explicit input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PruningError {
    /// Weight shape is empty or its product does not match the supplied values.
    ShapeMismatch,
    /// Any supplied number, or a derived score, is non-finite.
    NonFinite,
    /// Target sparsity is outside [0, 1].
    InvalidTargetSparsity,
    /// Activations do not have one value per column.
    ActivationShapeMismatch,
    /// Gradients do not match the weight shape.
    GradientShapeMismatch,
}

/// Analyze caller-supplied weights and return score-ranked candidates only.
pub fn analyze_pruning(request: &PruningRequest) -> Result<PruningResult, PruningError> {
    if request.rows == 0 || request.cols == 0
        || request.weights.len() != request.rows.checked_mul(request.cols).ok_or(PruningError::ShapeMismatch)?
    { return Err(PruningError::ShapeMismatch); }
    if !request.target_sparsity.is_finite() { return Err(PruningError::NonFinite); }
    if !(0.0..=1.0).contains(&request.target_sparsity) { return Err(PruningError::InvalidTargetSparsity); }
    if !request.weights.iter().all(|v| v.is_finite())
        || request.activations.as_ref().is_some_and(|v| !v.iter().all(|x| x.is_finite()))
        || request.gradients.as_ref().is_some_and(|v| !v.iter().all(|x| x.is_finite()))
    { return Err(PruningError::NonFinite); }
    if request.activations.as_ref().is_some_and(|v| v.len() != request.cols) { return Err(PruningError::ActivationShapeMismatch); }
    if request.gradients.as_ref().is_some_and(|v| v.len() != request.weights.len()) { return Err(PruningError::GradientShapeMismatch); }

    let abs: Vec<f64> = request.weights.iter().map(|w| w.abs()).collect();
    let n = abs.len();
    let zero_fraction = abs.iter().filter(|&&x| x == 0.0).count() as f64 / n as f64;
    let sum: f64 = abs.iter().sum();
    let sum_sq: f64 = abs.iter().map(|x| x * x).sum();
    if !sum.is_finite() || !sum_sq.is_finite() { return Err(PruningError::NonFinite); }
    let mut sorted = abs.clone(); sorted.sort_by(f64::total_cmp);
    let gini = if sum == 0.0 { None } else {
        let weighted: f64 = sorted.iter().enumerate().map(|(i, x)| (i + 1) as f64 * x).sum();
        Some((2.0 * weighted / (n as f64 * sum)) - (n as f64 + 1.0) / n as f64)
    };
    let l2 = sum_sq.sqrt();
    let root_n = (n as f64).sqrt();
    let hoyer = if l2 == 0.0 || n == 1 { None } else { Some((root_n - sum / l2) / (root_n - 1.0)) };
    let participation = (sum_sq > 0.0).then_some(sum * sum / sum_sq);
    let storage_metrics = vec![
        metric("storage_zero_fraction", Some(zero_fraction)),
        metric("storage_gini", gini), metric("storage_hoyer_sparsity", hoyer),
        metric("storage_participation_ratio", participation),
    ];
    let wanda_status = if request.activations.is_some() { "ready" } else { "needs_activations" }.to_string();
    let grad_status = if request.gradients.is_some() { "ready" } else { "needs_gradients" }.to_string();
    let mut groups: Vec<Vec<usize>> = match request.scope {
        PruningScope::Global => vec![(0..n).collect()],
        PruningScope::Row if request.rows == 1 || request.cols == 1 => vec![(0..n).collect()],
        PruningScope::Row => (0..request.rows).map(|r| (r * request.cols..(r + 1) * request.cols).collect()).collect(),
        PruningScope::Column if request.rows == 1 || request.cols == 1 => vec![(0..n).collect()],
        PruningScope::Column => (0..request.cols).map(|c| (0..request.rows).map(|r| r * request.cols + c).collect()).collect(),
    };
    let mut candidates = Vec::new();
    for (group, indices) in groups.iter_mut().enumerate() {
        let count = (request.target_sparsity * indices.len() as f64).ceil() as usize;
        let mut ranked: Vec<(usize, f64)> = indices.iter().copied().map(|i| (i, abs[i])).collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        for &(index, _) in ranked.iter().take(count) {
            let mut scores = vec![PruningScore { name: "magnitude".into(), value: Some(abs[index]), status: "ready".into() }];
            scores.push(PruningScore { name: "wanda".into(), value: request.activations.as_ref().map(|a| abs[index] * a[index % request.cols].abs()), status: wanda_status.clone() });
            scores.push(PruningScore { name: "movement".into(), value: request.gradients.as_ref().map(|g| abs[index] * g[index].abs()), status: grad_status.clone() });
            scores.push(PruningScore { name: "fisher".into(), value: request.gradients.as_ref().map(|g| (request.weights[index] * g[index]).powi(2)), status: grad_status.clone() });
            if scores.iter().any(|s| s.value.is_some_and(|v| !v.is_finite())) { return Err(PruningError::NonFinite); }
            candidates.push(PruningCandidate { index, row: index / request.cols, col: index % request.cols, group, scores });
        }
    }
    Ok(PruningResult { schema: crate::schema::SCHEMA_WEIGHT_PRUNING.into(), kind: "weight_pruning".into(), shape: [request.rows, request.cols], target_sparsity: request.target_sparsity, storage_metrics, wanda_status, movement_status: grad_status.clone(), fisher_status: grad_status, candidates })
}

fn metric(name: &str, value: Option<f64>) -> PruningMetric {
    PruningMetric { name: name.into(), value, status: if value.is_some() { "ready" } else { "undetermined" }.into(), family: "storage".into() }
}

#[cfg(test)]
mod tests;
