//! Explicit matrix-spectrum measurements. This module never reads a model or a file.
//!
//! `effective_rank` 与 `matrix_entropy` 都不是本模块算的：两者经
//! `atlas_compute::eval_finite_scalar` 委派给公式库登记行
//! `model_math.atlas::effective_rank` 与 `model_math.atlas::matrix_entropy`。两条登记行共享
//! 同一条内层式子 `-Σ p·log(clamp(p, floor, 1))`（`p = svdvals(x) / sum(svdvals(x))`），
//! 外层只差 `exp`：同一组 `(矩阵, floor)` 上 `effective_rank == exp(matrix_entropy)` 逐位成立。
//! 本模块只提供原始矩阵与显式 `floor`。
use atlas_formula::Value;
use serde::{Deserialize, Serialize};

/// `effective_rank` 的公式库登记 id（`crates/atlas-formula/formulas/model_math.atlas`）。
///
/// 生产路径只经 [`atlas_compute::eval_finite_scalar`] 取这个 id 的值——把公式名写进注释或
/// 标签不构成求值。
const EFFECTIVE_RANK_FORMULA: &str = "effective_rank";

/// `matrix_entropy` 的公式库登记 id（`crates/atlas-formula/formulas/model_math.atlas`）。
///
/// 与 [`EFFECTIVE_RANK_FORMULA`] 同参同域：同一个 `(矩阵, floor)` 上两者满足
/// `effective_rank == exp(matrix_entropy)`。生产路径同样只经
/// [`atlas_compute::eval_finite_scalar`] 取这个 id 的值。
const MATRIX_ENTROPY_FORMULA: &str = "matrix_entropy";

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
    // 有效秩与矩阵熵都不是本模块的算术：矩阵与 `entropy_floor` 交给公式库登记行求值。
    // 两条登记行共享同一条内层式子，`effective_rank == exp(matrix_entropy)` 逐位成立；
    // 把 floor 也当权重的手写同式会给出不同的字节形态，判定见模块测试。
    let (erank, erank_reason) = eval_spectrum_formula(
        EFFECTIVE_RANK_FORMULA,
        &request.matrix,
        request.rows,
        request.cols,
        request.entropy_floor,
    );
    let (entropy, entropy_reason) = eval_spectrum_formula(
        MATRIX_ENTROPY_FORMULA,
        &request.matrix,
        request.rows,
        request.cols,
        request.entropy_floor,
    );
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
        metric_with_reason("effective_rank", erank, "count", erank_reason),
        metric("stable_rank", stable_rank, "count"),
        metric("participation_ratio", participation, "count"),
        metric_with_reason("matrix_entropy", entropy, "nat", entropy_reason),
        metric("top_k_energy_share", top_energy, "share"),
        metric("numerical_rank", numerical_rank, "count"),
        metric("condition_number", condition, "ratio"),
    ];
    Ok(SpectralResult { schema: crate::schema::SCHEMA_WEIGHT_SPECTRUM.to_string(), shape: [request.rows, request.cols], singular_values: s, metrics, input_kind: "explicit_matrix".into(), kernel: kernel.into() })
}

/// 组件级求值入口：适配器 `weights.spectrum` 臂按这一条取谱结果。
///
/// 与 [`analyze_spectrum`] 同参、同域、同返回，逐位同结果。`effective_rank` 与
/// `matrix_entropy` 两条公式库登记行的生产方入口就是这一条。
pub fn evaluate_spectrum(request: &SpectralRequest) -> Result<SpectralResult, SpectralError> {
    analyze_spectrum(request)
}

fn metric(name: &str, value: Option<f64>, unit: &str) -> SpectralMetric {
    metric_with_reason(name, value, unit, None)
}

/// 同 [`metric`]，但允许调用点给出**具名缺失原因**（公式域外失败等），不被默认的
/// 「空谱 / 零能量」文案顶替。
fn metric_with_reason(
    name: &str,
    value: Option<f64>,
    unit: &str,
    missing: Option<String>,
) -> SpectralMetric {
    // 非有限值（溢出 / 除零）不冒充读数：value=None、status=undetermined、reason 具名。
    let finite = value.filter(|candidate| candidate.is_finite());
    let reason = if finite.is_some() {
        None
    } else if value.is_some() {
        Some("non_finite: 溢出或除零，数值不是可信读数".to_string())
    } else {
        missing.or_else(|| Some("undefined for empty or zero-energy spectrum".to_string()))
    };
    SpectralMetric {
        name: name.into(),
        value: finite,
        unit: unit.into(),
        status: if finite.is_some() { "ready" } else { "undetermined" }.into(),
        reason,
    }
}



/// 谱类派生量的唯一求值路径：把**原始矩阵**与显式 `floor` 交给公式库登记行。
///
/// `effective_rank` 与 `matrix_entropy` 都从这条入口取值，只差登记 id：两条登记行的形参
/// 同为 `x: u[a, b], floor: scalar`，同一组实参对两者就是同一次口径。
///
/// 为什么喂矩阵而不是已经算出的奇异值：登记行的形参就是 `x: u[a, b]`，谱原语 `svdvals`
/// 在公式里；喂奇异值向量等于绕开登记行自己改口径。代价是每个请求多一次精确 SVD——
/// 与 [`analyze_spectrum`] 用的 `atlas_eig::singular_values` 是同一份 `atlas_nla_core`
/// 内核，同一输入逐位同值，不引入漂移。
///
/// 失败不折成 0：域外（零能量谱让归一化概率未定义）或公式层错误返回具名理由（点名公式
/// 与失败分类），由 [`metric_with_reason`] 记成 `undetermined`、`value = None`。
fn eval_spectrum_formula(
    name: &str,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    floor: f64,
) -> (Option<f64>, Option<String>) {
    let args = [
        Value::Matrix {
            rows,
            cols,
            data: matrix.to_vec(),
        },
        Value::Scalar(floor),
    ];
    match atlas_compute::eval_finite_scalar(name, &args) {
        Ok(value) => (Some(value), None),
        Err(failure) => (
            None,
            Some(format!("formula_{name}_{}: {}", failure.kind(), failure.reason())),
        ),
    }
}

/// 公式绑定表：派生量名 → 公式库登记 id（与 `crates/atlas-train` 的迁移事实同一口径）。
///
/// 表里没有算术：`effective_rank` / `matrix_entropy` 的值全部来自 [`atlas_compute::eval_finite_scalar`]
/// 的公共执行切片。这张表只声明委派事实，给清单生成器（`formula_bindings` 扫描）与
/// 审计提供「这个量是经公式库算的」结构证据，不是第二个实现。
///
/// 右边写字面量而不是 [`EFFECTIVE_RANK_FORMULA`]：清单生成器只认 JSON 里的字面量或
/// `let` 别名，带类型注解的 `const` 不在它的别名口径里。
pub fn formula_bindings() -> serde_json::Value {
    serde_json::json!({
        "formula_bindings": {
            "effective_rank": "effective_rank",
            "matrix_entropy": "matrix_entropy"
        }
    })
}

#[cfg(test)]
mod tests;
