//! Eckart–Young 尾部界、Weyl 秩区间与 Davis–Kahan 子空间判据。
//!
//! 数学定义来自 K2 报告（`research/kseries_20261107/K2/`，文献见该报告 §1）：
//! Eckart–Young (1936)、Mirsky (1960)、Weyl (1912)、Davis–Kahan (1970)、
//! Wedin (1972，纸面登记未实测)、Gillis–Vavasis (2015/2018，结构约束 no-go)。
//!
//! 能表达的闭式量同时登记在公式语言里（`formulas/lowrank.atlas`）；
//! 需要尾求和 / 秩扫描的量落在本模块的纯函数里。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{LowrankError, SCHEMA_LOWRANK_BOUND, SCHEMA_LOWRANK_BOUND_REQUEST};

/// 范数轴（声明的 estimator，不是代码分支默认）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Norm {
    /// Frobenius 范数。
    Frobenius,
    /// 谱范数。
    Spectral,
    /// 核范数。
    Nuclear,
}

/// 低秩界请求（`atlas.lowrank_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct LowrankRequest {
    /// 降序、非负的奇异值谱（KA0 显式给定 / L1 由 `weights.spectrum` 生产）。
    pub spectrum: Vec<f64>,
    /// 范数轴。
    pub norm: Norm,
    /// 秩预算 `r`（与 `target_precision` 二选一必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_budget: Option<usize>,
    /// 目标精度 `ε`（给定时输出 `required_rank`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_precision: Option<f64>,
    /// 扰动范数界 `η`（缺失时扰动类输出不产出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perturbation_bound: Option<f64>,
    /// 数值秩阈值 `τ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_threshold: Option<f64>,
    /// 子空间界的簇边界 `r`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_index: Option<usize>,
}

/// 谱端口的调用方声明（E1 接线）：谱来自 `weights.spectrum` 产物，
/// 这里的字段是**调用方决策**（范数轴 / 秩预算），不是谱能推断的东西。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LowrankParams {
    /// 契约标识（serde default：装配层不必手填）。
    #[serde(default = "default_params_schema")]
    pub schema: String,
    /// 范数轴。
    pub norm: Norm,
    /// 秩预算 `r`（与 `target_precision` 二选一必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_budget: Option<usize>,
    /// 目标精度 `ε`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_precision: Option<f64>,
    /// 扰动范数界 `η`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perturbation_bound: Option<f64>,
    /// 数值秩阈值 `τ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_threshold: Option<f64>,
    /// 子空间界的簇边界 `r`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_index: Option<usize>,
}

/// 由 `weights.spectrum` 产物 + 调用方声明装配请求（E1 单一实现）。
///
/// 谱的降序契约由调用方核对：`SpectralResult.singular_values` 本就降序，
/// 这里按请求契约再验一次（非降序/负值/非有限 ⇒ 具名拒绝，不静默重排）。
fn default_params_schema() -> String {
    crate::SCHEMA_LOWRANK_BOUND_PARAMS.into()
}

/// 由谱端口与调用方声明装配低秩界请求；谱须非空、非负、降序，违例即具名拒绝且不静默重排。
pub fn request_from_spectrum(
    spectrum: &SpectrumPort,
    params: &LowrankParams,
) -> Result<LowrankRequest, String> {
    let values = &spectrum.singular_values;
    if values.is_empty() {
        return Err("spectrum.singular_values 为空：没有谱就没有界".into());
    }
    let mut previous = f64::INFINITY;
    for value in values {
        if !value.is_finite() || *value < 0.0 {
            return Err(format!("spectrum 含非有限/负奇异值 {value}"));
        }
        if *value > previous {
            return Err("spectrum 非降序：lowrank 契约要求降序谱（weights.spectrum 本就降序；请检查来源）".into());
        }
        previous = *value;
    }
    Ok(LowrankRequest {
        spectrum: values.clone(),
        norm: params.norm.clone(),
        rank_budget: params.rank_budget,
        target_precision: params.target_precision,
        perturbation_bound: params.perturbation_bound,
        rank_threshold: params.rank_threshold,
        cluster_index: params.cluster_index,
    })
}

/// 谱端口的最小读取视图（避免 atlas-lowrank 依赖 atlas-weights：
/// 结构由装配层用 serde 从 `atlas.weight_spectrum/1` 反序列化成本类型）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectrumPort {
    /// 契约标识（`atlas.weight_spectrum/1`）。
    pub schema: String,
    /// 降序奇异值。
    pub singular_values: Vec<f64>,
}

/// 低秩界产物（`atlas.lowrank_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct LowrankBound {
    /// 固定为 [`crate::SCHEMA_LOWRANK_BOUND`]。
    pub schema: String,
    /// 范数轴。
    pub norm: Norm,
    /// 谱长 `p`。
    pub spectrum_len: usize,
    /// 最优截断误差 `E_N(r)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_error: Option<f64>,
    /// 最小所需秩 `r_min(ε)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_rank: Option<usize>,
    /// τ-数值秩区间 `[lo, hi]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_interval: Option<[usize; 2]>,
    /// Davis–Kahan `sinΘ` 上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subspace_bound: Option<f64>,
    /// 结构约束下的无约束松弛下界（需要矩阵本体；缺失时 `null`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_lower_bound: Option<f64>,
    /// 结构约束（加权 / ℓ1 / 鲁棒 PCA）最优值的 no-go：只给无约束下界参照，
    /// 约束最优值一般 NP-hard，需约束求解器 + 实例结构声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_no_go: Option<String>,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 校验谱：非空、降序、非负。未降序是契约违例 ⇒ 报错，不重排兜底。
fn check_spectrum(spectrum: &[f64]) -> Result<(), LowrankError> {
    if spectrum.is_empty() {
        return Err(LowrankError::missing("spectrum_absent: 谱为空"));
    }
    if spectrum.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(LowrankError::missing(
            "spectrum_invalid: 谱含负值或非有限值",
        ));
    }
    for pair in spectrum.windows(2) {
        if pair[0] < pair[1] {
            return Err(LowrankError::missing(format!(
                "spectrum_not_descending: σ[{}] = {} < σ[{}] = {}（契约要求降序，不重排兜底）",
                spectrum.iter().position(|v| *v == pair[0]).unwrap_or(0),
                pair[0],
                spectrum.iter().position(|v| *v == pair[1]).unwrap_or(0),
                pair[1]
            )));
        }
    }
    Ok(())
}

/// Frobenius 尾部 `E_F(r) = (Σ_{i≥r} σ_i²)^{1/2}`。
pub fn tail_frobenius(spectrum: &[f64], r: usize) -> Result<f64, LowrankError> {
    check_spectrum(spectrum)?;
    if r > spectrum.len() {
        return Err(LowrankError::missing(format!(
            "rank_out_of_range: r={r} > p={}",
            spectrum.len()
        )));
    }
    let sum_sq: f64 = spectrum[r..].iter().map(|v| v * v).sum();
    Ok(sum_sq.sqrt())
}

/// 谱范数尾部 `E_2(r) = σ_r`（`r = p` 时为 0）。
pub fn tail_spectral(spectrum: &[f64], r: usize) -> Result<f64, LowrankError> {
    check_spectrum(spectrum)?;
    if r > spectrum.len() {
        return Err(LowrankError::missing(format!(
            "rank_out_of_range: r={r} > p={}",
            spectrum.len()
        )));
    }
    Ok(if r == spectrum.len() {
        0.0
    } else {
        spectrum[r]
    })
}

/// 核范数尾部 `E_*(r) = Σ_{i≥r} σ_i`。
pub fn tail_nuclear(spectrum: &[f64], r: usize) -> Result<f64, LowrankError> {
    check_spectrum(spectrum)?;
    if r > spectrum.len() {
        return Err(LowrankError::missing(format!(
            "rank_out_of_range: r={r} > p={}",
            spectrum.len()
        )));
    }
    Ok(spectrum[r..].iter().sum())
}

/// 最小所需秩 `r_min(ε; N) = min{r : E_N(r) ≤ ε}`。
pub fn required_rank(
    spectrum: &[f64],
    epsilon: f64,
    norm: Norm,
) -> Result<usize, LowrankError> {
    check_spectrum(spectrum)?;
    if epsilon < 0.0 {
        return Err(LowrankError::missing(format!(
            "epsilon_negative: ε={epsilon} < 0"
        )));
    }
    for r in 0..=spectrum.len() {
        let tail = match norm {
            Norm::Frobenius => tail_frobenius(spectrum, r)?,
            Norm::Spectral => tail_spectral(spectrum, r)?,
            Norm::Nuclear => tail_nuclear(spectrum, r)?,
        };
        if tail <= epsilon {
            return Ok(r);
        }
    }
    // 单调性保证循环必返回；这一行是类型完整的兜底，不是默认值。
    Ok(spectrum.len())
}

/// τ-数值秩区间 `[#{σ > τ+η}, #{σ > τ−η}]`（Weyl 直接推论）。
pub fn rank_interval(
    spectrum: &[f64],
    tau: f64,
    eta: f64,
) -> Result<[usize; 2], LowrankError> {
    check_spectrum(spectrum)?;
    if eta < 0.0 {
        return Err(LowrankError::missing(format!(
            "eta_negative: η={eta} < 0"
        )));
    }
    let hi = spectrum.iter().filter(|v| **v > tau + eta).count();
    let lo = spectrum.iter().filter(|v| **v > tau - eta).count();
    Ok([hi, lo])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LowrankError> {
    atlas_compute::eval_scalar(name, args).map_err(LowrankError::from)
}

impl From<atlas_compute::ExecFailure> for LowrankError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LowrankError::Undetermined(failure.reason().to_string())
    }
}

/// Davis–Kahan `sinΘ` 上界 `η/(gap−η)`；`gap ≤ η` 时数学不适用。
/// 数学定义唯一来源是公式 `lowrank_subspace_bound`，生产路径经求值器取值。
pub fn subspace_bound(gap: f64, eta: f64) -> Result<f64, LowrankError> {
    if !gap.is_finite() || !eta.is_finite() {
        return Err(LowrankError::undetermined(format!(
            "non_finite: gap={gap}, η={eta}"
        )));
    }
    if eta < 0.0 {
        return Err(LowrankError::missing(format!(
            "eta_negative: η={eta} < 0"
        )));
    }
    if gap <= eta {
        return Err(LowrankError::undetermined(format!(
            "gap_le_eta: gap={gap} ≤ η={eta} ⇒ DK 分母非正，子空间界不适用（附 gap 与 η）"
        )));
    }
    eval_scalar(
        "lowrank_subspace_bound",
        &[
            atlas_formula::Value::Scalar(gap),
            atlas_formula::Value::Scalar(eta),
        ],
    )
}

/// 结构约束 no-go：无约束松弛是约束最优值的下界；约束最优值本身需要求解器。
pub fn associativity_no_go() -> LowrankError {
    LowrankError::needs_backend(
        "structured_constraint_nphard: 加权/ℓ1/鲁棒 PCA 低秩近似一般 NP-hard（Gillis–Vavasis）；\
         只输出无约束下界参照，约束最优值需约束求解器 + 实例结构声明",
    )
}

/// 由请求产出低秩界；缺输入/条件不成立时产出带原因的三态。
pub fn evaluate_lowrank(request: &LowrankRequest) -> Result<LowrankBound, LowrankError> {
    check_spectrum(&request.spectrum)?;
    let p = request.spectrum.len();
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;

    let mut bound = LowrankBound {
        schema: SCHEMA_LOWRANK_BOUND.into(),
        norm: request.norm,
        spectrum_len: p,
        tail_error: None,
        required_rank: None,
        rank_interval: None,
        subspace_bound: None,
        structured_lower_bound: None,
        structured_no_go: Some(associativity_no_go().reason().to_string()),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "lowrank_optimality_bound",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "subspace_bound": "lowrank_subspace_bound",
            },
            "inputs": "declared",
            "note": "Davis–Kahan 子空间界经公式求值器；Frobenius/核范数尾部是尾求和、谱尾部是数组 gather、\
                     required_rank 是逐 rank 扫描、rank_interval 是计数归约，均非闭式标量公式量，留在 Rust 纯函数",
            "literature": [
                "Eckart-Young (1936), doi:10.1007/BF02288367",
                "Mirsky (1960), doi:10.1093/qmath/11.1.50",
                "Davis-Kahan (1970), doi:10.1137/0707001",
                "Gillis-Vavasis (2018), doi:10.1287/moor.2017.0883",
            ],
        }),
    };

    if let Some(r) = request.rank_budget {
        let tail = match request.norm {
            Norm::Frobenius => tail_frobenius(&request.spectrum, r)?,
            Norm::Spectral => tail_spectral(&request.spectrum, r)?,
            Norm::Nuclear => tail_nuclear(&request.spectrum, r)?,
        };
        bound.tail_error = Some(tail);
    }

    if let Some(epsilon) = request.target_precision {
        bound.required_rank = Some(required_rank(&request.spectrum, epsilon, request.norm)?);
    }

    if let (Some(tau), Some(eta)) = (request.rank_threshold, request.perturbation_bound) {
        let interval = rank_interval(&request.spectrum, tau, eta)?;
        bound.rank_interval = Some(interval);
        // 区间宽度 ≥ 1 ⇒ 单点秩在该扰动预算下不可辨识
        if interval[1].saturating_sub(interval[0]) >= 1 {
            status = "undetermined".into();
            reason = Some(format!(
                "rank_not_identifiable: τ={tau}, η={eta} ⇒ τ-数值秩落区间 [{}, {}]（宽度 ≥1），\
                 任何单点秩读数不成立",
                interval[0], interval[1]
            ));
        }
    }

    if let (Some(r), Some(eta)) = (request.cluster_index, request.perturbation_bound) {
        // 先验版 δ ≥ gap_A − η；gap_A = σ_r − σ_{r+1}
        let gap_a = if r < p {
            request.spectrum[r] - request.spectrum[r + 1]
        } else {
            request.spectrum[p - 1]
        };
        match subspace_bound(gap_a, eta) {
            Ok(value) => bound.subspace_bound = Some(value),
            Err(error) => {
                if status == "ready" {
                    status = "undetermined".into();
                    reason = Some(error.reason().to_string());
                }
            }
        }
    }

    // 结构约束：本轮不提供矩阵本体 ⇒ needs_backend（无约束下界已产出）。
    if request.rank_budget.is_some() && bound.tail_error.is_some() {
        // 无约束尾部界就是约束最优值的下界参照（E_F(r) ≤ 约束最优值）；
        // 约束最优值本身需要求解器，不冒充已算出。
        bound.structured_lower_bound = None;
    }

    bound.status = status;
    bound.reason = reason;
    Ok(bound)
}

/// 序列化用的请求 schema 标识（供 adapter 与测试引用）。
pub fn request_schema() -> &'static str {
    SCHEMA_LOWRANK_BOUND_REQUEST
}

#[cfg(test)]
mod tests;
