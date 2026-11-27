//! 核方法与 Nyström 近似的误差界（K 系列 K21 裁决接入）。
//!
//! K21 的裁决是 `边`：对象是「给定显式核矩阵 `K` 与秩预算 `k`，Nyström / 随机傅里叶特征
//! （RFF）近似的误差能否由杠杆值/谱尾闭式界定，并与精确核比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的谱尾、杠杆值平方和与特征维数。本模块不读 payload，不加载任何模型，
//! 不计算核矩阵的伪逆。
//!
//! # 诚实边界
//!
//! Nyström 抽样界 `E‖K − K̃‖_F² ≤ ‖K − K_k‖_F² + (n/k)·Σℓ_i²`（Drineas–Mahoney 型）与
//! RFF 的 JL 型失败概率 `2·exp(−D·ε²/2)` 是已发表结果；**精确的杠杆值需要核矩阵**，
//! 未声明 ⇒ `undetermined(leverage_needs_kernel)`。与 **K12**（一般矩阵随机 SVD）、
//! **K2**（确定性最优）不混：本模块是**核矩阵专用**（PSD + 杠杆值）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_NYSTROM, SCHEMA_NYSTROM_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum NystromError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的核矩阵与数据点。
    NeedsBackend(String),
}

impl NystromError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        NystromError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        NystromError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        NystromError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            NystromError::Missing(reason)
            | NystromError::Undetermined(reason)
            | NystromError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.nystrom_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NystromRequest {
    /// 核矩阵阶 `n`。
    pub n: u32,
    /// 秩预算 / 采样列数 `k`。
    pub k: u32,
    /// 谱尾平方 `‖K − K_k‖_F² = Σ_{i>k} λ_i²`。
    pub tail_sq: f64,
    /// 杠杆值平方和 `Σ_i ℓ_i²`（缺省不报杠杆值修正项）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leverage_sq_sum: Option<f64>,
    /// RFF 特征维数 `D`（缺省不报 RFF 读数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rff_dim: Option<u32>,
    /// RFF 精度 `ε`（与 `rff_dim` 同时给出才报）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rff_epsilon: Option<f64>,
}

/// 读数（产物 `atlas.nystrom/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Nystrom {
    /// 产物 schema 标识。
    pub schema: String,
    /// 核矩阵阶。
    pub n: u32,
    /// 秩预算。
    pub k: u32,
    /// 谱尾平方。
    pub tail_sq: f64,
    /// Nyström 误差平方界（含杠杆值修正）。
    pub error_sq_bound: f64,
    /// 仅谱尾的基线界 `(1 + n/k)·tail_sq`。
    pub baseline_sq_bound: f64,
    /// 杠杆值修正项 `(n/k)·Σℓ_i²`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leverage_term: Option<f64>,
    /// RFF 失败概率（若给出 `rff_dim` 与 `rff_epsilon`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rff_failure_probability: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, NystromError> {
    atlas_compute::eval_scalar(name, args).map_err(NystromError::from)
}

impl From<atlas_compute::ExecFailure> for NystromError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        NystromError::Undetermined(failure.reason().to_string())
    }
}

/// 仅谱尾的 Nyström 基线界 `(1 + n/k)·‖K − K_k‖_F²`：数学定义唯一来源是公式 nystrom_baseline_bound。
pub fn baseline_error_sq_bound(tail_sq: f64, n: u32, k: u32) -> Result<f64, NystromError> {
    if !(tail_sq >= 0.0) || !tail_sq.is_finite() {
        return Err(NystromError::undetermined(format!(
            "tail_sq_invalid: 谱尾平方必须非负有限，收到 {tail_sq}"
        )));
    }
    if k == 0 {
        return Err(NystromError::undetermined("k_zero: 秩预算必须 ≥ 1"));
    }
    eval_scalar(
        "nystrom_baseline_bound",
        &[
            atlas_formula::Value::Scalar(tail_sq),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(k as f64),
        ],
    )
}

/// 含杠杆值修正的 Nyström 误差平方界 `(1+n/k)·tail_sq + (n/k)·Σℓ_i²`：公式 nystrom_leverage_bound 单一给出。
pub fn leverage_error_sq_bound(
    tail_sq: f64,
    leverage_sq_sum: f64,
    n: u32,
    k: u32,
) -> Result<f64, NystromError> {
    if !(leverage_sq_sum >= 0.0) || !leverage_sq_sum.is_finite() {
        return Err(NystromError::undetermined(format!(
            "leverage_invalid: 杠杆值平方和必须非负有限，收到 {leverage_sq_sum}"
        )));
    }
    // 复用基线界对 tail_sq/k 的输入校验；全界由公式单一给出，不在此手写加法。
    baseline_error_sq_bound(tail_sq, n, k)?;
    eval_scalar(
        "nystrom_leverage_bound",
        &[
            atlas_formula::Value::Scalar(tail_sq),
            atlas_formula::Value::Scalar(leverage_sq_sum),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(k as f64),
        ],
    )
}

/// RFF 失败概率 `2·exp(−D·ε²/2)`（JL 型）：公式 nystrom_rff_failure 单一给出。
pub fn rff_failure_probability(rff_dim: u32, epsilon: f64) -> Result<f64, NystromError> {
    if rff_dim == 0 {
        return Err(NystromError::undetermined("rff_dim_zero: 特征维数必须 ≥ 1"));
    }
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(NystromError::undetermined(format!(
            "epsilon_invalid: ε = {epsilon} 必须为正有限"
        )));
    }
    eval_scalar(
        "nystrom_rff_failure",
        &[
            atlas_formula::Value::Scalar(rff_dim as f64),
            atlas_formula::Value::Scalar(epsilon),
        ],
    )
}

/// 由请求产出 Nyström 读数。
pub fn evaluate_nystrom(request: &NystromRequest) -> Result<Nystrom, NystromError> {
    if request.n == 0 {
        return Err(NystromError::undetermined("n_zero: 核矩阵阶必须 ≥ 1"));
    }
    if request.k > request.n {
        return Err(NystromError::undetermined(format!(
            "k_exceeds_n: k = {} > n = {}",
            request.k, request.n
        )));
    }
    let baseline = baseline_error_sq_bound(request.tail_sq, request.n, request.k)?;
    let leverage_term = match request.leverage_sq_sum {
        Some(sum) => Some(eval_scalar(
            "nystrom_leverage_term",
            &[
                atlas_formula::Value::Scalar(request.n as f64),
                atlas_formula::Value::Scalar(request.k as f64),
                atlas_formula::Value::Scalar(sum),
            ],
        )?),
        None => None,
    };
    let error_sq = leverage_error_sq_bound(
        request.tail_sq,
        request.leverage_sq_sum.unwrap_or(0.0),
        request.n,
        request.k,
    )?;
    let rff = match (request.rff_dim, request.rff_epsilon) {
        (Some(d), Some(eps)) => Some(rff_failure_probability(d, eps)?),
        _ => None,
    };
    Ok(Nystrom {
        schema: SCHEMA_NYSTROM.into(),
        n: request.n,
        k: request.k,
        tail_sq: request.tail_sq,
        error_sq_bound: error_sq,
        baseline_sq_bound: baseline,
        leverage_term,
        rff_failure_probability: rff,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "kernel_nystrom_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "baseline_sq_bound": "nystrom_baseline_bound",
                "error_sq_bound": "nystrom_leverage_bound",
                "leverage_term": "nystrom_leverage_term",
                "rff_failure_probability": "nystrom_rff_failure",
            },
            "note": "显式谱尾/杠杆值/特征维数上的核近似误差界；不计算核矩阵伪逆",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn nystrom_request_schema() -> &'static str {
    SCHEMA_NYSTROM_REQUEST
}
