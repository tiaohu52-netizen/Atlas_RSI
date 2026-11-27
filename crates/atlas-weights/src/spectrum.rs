//! Explicit matrix-spectrum measurements. This module never reads a model or a file.
use serde::{Deserialize, Serialize};

#[cfg(feature = "schema")]
use schemars::JsonSchema;

/// Input for an explicit dense matrix spectrum calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SpectralRequest {
    /// Row-major matrix values supplied by the caller.
    pub matrix: Vec<f64>,
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Caller-declared relative tolerance for numerical rank.
    pub relative_tolerance: f64,
    /// Caller-declared probability floor used by the smoothed entropy estimator.
    pub entropy_floor: f64,
    /// Caller-requested top-k energy count.
    pub top_k: usize,
}

/// One derived spectral metric, preserving undefined states instead of substituting zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SpectralMetric {
    /// Metric identity.
    pub name: String,
    /// Value, absent when the quantity is undefined for the supplied spectrum.
    pub value: Option<f64>,
    /// Unit or count convention.
    pub unit: String,
    /// Machine-readable result state.
    pub status: String,
    /// Why the value is absent, if applicable.
    pub reason: Option<String>,
}

/// Spectrum report for a caller-supplied explicit matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SpectralResult {
    /// Result contract.
    pub schema: String,
    /// Input dimensions.
    pub shape: [usize; 2],
    /// Descending singular values.
    pub singular_values: Vec<f64>,
    /// Derived metrics.
    pub metrics: Vec<SpectralMetric>,
    /// Evidence origin is always an explicit request value, never inferred from a model.
    pub input_kind: String,
    /// 实际使用的数值内核：`exact_1x1` / `exact_2x1` / `exact_1x2` / `exact_diagonal` / `jacobi`。
    /// 2×2 与更大矩阵统一走单侧 Jacobi（不构造 AᵀA，避免条件数平方）；
    /// 对角矩阵直接取 |对角元|（避免 1e±200 在平方时溢出/下溢）。
    /// 短边超过 [`MAX_EXACT_SVD_DIM`] 或长边超过 [`MAX_EXACT_SVD_EXTENT`] 的矩阵
    /// 不在此列——它们如实返回 `NeedsBackend`。
    pub kernel: String,
}

/// Errors are returned to the adapter for an explicit missing/backend/error result.
#[derive(Debug, Clone, PartialEq)]
pub enum SpectralError {
    /// Matrix dimensions do not match the values or are empty.
    Shape,
    /// A numeric input or numeric request parameter is non-finite/invalid.
    NonFinite,
    /// 精确内核在扫描预算内未收敛：不返回近似值冒充精确值。
    NotConverged {
        /// 输入矩阵行数。
        rows: usize,
        /// 输入矩阵列数。
        cols: usize,
    },
    /// The bounded exact kernel is not available for this shape.
    NeedsBackend {
        /// 输入矩阵行数。
        rows: usize,
        /// 输入矩阵列数。
        cols: usize,
    },
}

/// 精确 SVD 内核的短边上界。1x1/2x1/1x2 走闭式；2×2 与更大矩阵走单侧 Jacobi，
/// 其代价是 O(m·n²)（n 为短边），因此上界只约束短边；长边另有 [`MAX_EXACT_SVD_EXTENT`]。
/// 超过任一上界仍如实 `NeedsBackend`（不静默截断、不假装）。
pub const MAX_EXACT_SVD_DIM: usize = 64;

/// 精确 SVD 内核的长边上界。短边 ≤ [`MAX_EXACT_SVD_DIM`] 时，拉长矩阵仍由
/// 单侧 Jacobi 精确求解；长边超过此界则请求声明的数值后端。
/// 上界取 1024：最坏代价约 1024·64² ≈ 4.2M 次乘加/扫描，仍在单次测量预算内。
pub const MAX_EXACT_SVD_EXTENT: usize = 1024;

/// Compute exact singular values and spectral summaries for explicit matrices whose
/// shorter side is at most [`MAX_EXACT_SVD_DIM`] and longer side at most
/// [`MAX_EXACT_SVD_EXTENT`]. Larger matrices remain expressible but request a
/// declared numerical backend.
pub fn analyze_spectrum(request: &SpectralRequest) -> Result<SpectralResult, SpectralError> {
    if request.rows == 0 || request.cols == 0 || request.matrix.len() != request.rows.saturating_mul(request.cols) {
        return Err(SpectralError::Shape);
    }
    if !request.matrix.iter().all(|x| x.is_finite())
        || !request.relative_tolerance.is_finite()
        || request.relative_tolerance <= 0.0
        || !request.entropy_floor.is_finite()
        || request.entropy_floor <= 0.0
        || request.entropy_floor >= 1.0
    {
        return Err(SpectralError::NonFinite);
    }
    let (s, kernel) = match (request.rows, request.cols) {
        (rows, cols)
            if rows.min(cols) <= MAX_EXACT_SVD_DIM && rows.max(cols) <= MAX_EXACT_SVD_EXTENT =>
        {
            let svd = atlas_eig::singular_values(&request.matrix, rows, cols).map_err(|error| {
                match error {
                    atlas_eig::SvdError::Shape { .. } => SpectralError::Shape,
                    atlas_eig::SvdError::NonFinite => SpectralError::NonFinite,
                    atlas_eig::SvdError::NotConverged { rows, cols } => {
                        SpectralError::NotConverged { rows, cols }
                    }
                }
            })?;
            (svd.values, svd.kernel)
        }
        (rows, cols) => return Err(SpectralError::NeedsBackend { rows, cols }),
    };
    let sum: f64 = s.iter().sum();
    let energy: f64 = s.iter().map(|x| x * x).sum();
    let smax = s.first().copied();
    let p: Vec<f64> = if sum > 0.0 { s.iter().map(|x| x / sum).collect() } else { Vec::new() };
    let entropy = if p.is_empty() { None } else { Some(p.iter().map(|x| -x.max(request.entropy_floor).ln() * x.max(request.entropy_floor)).sum::<f64>()) };
    let erank = entropy.map(f64::exp);
    let stable_rank = smax.filter(|x| *x > 0.0).map(|x| energy / (x * x));
    let s4: f64 = s.iter().map(|x| x.powi(4)).sum();
    let participation = (s4 > 0.0).then_some(energy * energy / s4);
    let numerical_rank = smax.map(|max| s.iter().filter(|&&x| x > request.relative_tolerance * max).count() as f64);
    let condition = match (smax, s.last().copied()) { (Some(max), Some(min)) if min > 0.0 => Some(max / min), (Some(_), Some(_)) => Some(f64::INFINITY), _ => None };
    let top_energy = if energy > 0.0 { Some(s.iter().take(request.top_k).map(|x| x * x).sum::<f64>() / energy) } else { None };
    let metrics = vec![
        metric("frobenius_norm", Some(energy.sqrt()), "u"),
        metric("spectral_norm", smax, "u"),
        metric("nuclear_norm", Some(sum), "u"),
        metric("effective_rank", erank, "count"),
        metric("stable_rank", stable_rank, "count"),
        metric("participation_ratio", participation, "count"),
        metric("matrix_entropy", entropy, "nat"),
        metric("top_k_energy_share", top_energy, "share"),
        metric("numerical_rank", numerical_rank, "count"),
        metric("condition_number", condition, "ratio"),
    ];
    Ok(SpectralResult { schema: crate::schema::SCHEMA_WEIGHT_SPECTRUM.to_string(), shape: [request.rows, request.cols], singular_values: s, metrics, input_kind: "explicit_matrix".into(), kernel: kernel.into() })
}

fn metric(name: &str, value: Option<f64>, unit: &str) -> SpectralMetric {
    // 非有限值（溢出 / 除零）不冒充读数：value=None、status=undetermined、reason 具名。
    let finite = value.filter(|candidate| candidate.is_finite());
    let reason = if finite.is_some() {
        None
    } else if value.is_some() {
        Some("non_finite: 溢出或除零，数值不是可信读数".to_string())
    } else {
        Some("undefined for empty or zero-energy spectrum".to_string())
    };
    SpectralMetric {
        name: name.into(),
        value: finite,
        unit: unit.into(),
        status: if finite.is_some() { "ready" } else { "undetermined" }.into(),
        reason,
    }
}



#[cfg(test)]
mod tests;
