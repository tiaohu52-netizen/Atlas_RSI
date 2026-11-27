//! 张量分解的秩、唯一性与不可判定性（K 系列 K15 裁决接入）。
//!
//! K15 的裁决是 `边`（含**内部 no-go**）：对象是「给定显式小张量，CP/Tucker 秩、border rank
//! 与唯一性能否计算，并给出张量秩 NP-hard 的严格边界与矩阵 SVD 最优性的失效条件」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的张量形状声明。本模块不读 payload，不加载任何模型，不计算张量秩。
//!
//! # 诚实边界（no-go）
//!
//! **张量秩一般不可高效计算**（Håstad NP-complete；Hillar–Lim：大多数张量问题 NP-hard）。
//! 本模块因此**只登记上界与 no-go 语义**，请求精确 CP/border rank 一律
//! `undetermined(tensor_rank_nphard)`，**不**成为求解器组件、**不**用矩阵 SVD 冒充张量分解。
//! 矩阵情形的 Eckart–Young 最优性（K2）**在张量情形失效**（无 SVD、无最优低秩逼近保证）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_TENSORRANK, SCHEMA_TENSORRANK_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum TensorRankError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立（含 no-go）。
    Undetermined(String),
    /// 需要 L1 的权重张量。
    NeedsBackend(String),
}

impl TensorRankError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        TensorRankError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        TensorRankError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        TensorRankError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            TensorRankError::Missing(reason)
            | TensorRankError::Undetermined(reason)
            | TensorRankError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.tensorrank_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorRankRequest {
    /// 张量各模的维数（≥ 2 个）。
    pub dims: Vec<u32>,
    /// 是否请求精确 CP 秩（会 `undetermined`）。
    #[serde(default)]
    pub request_cp_rank: bool,
    /// 是否请求 border rank（会 `undetermined`）。
    #[serde(default)]
    pub request_border_rank: bool,
}

/// 读数（产物 `atlas.tensorrank/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorRank {
    /// 产物 schema 标识。
    pub schema: String,
    /// 张量各模维数。
    pub dims: Vec<u32>,
    /// CP 秩上界 `min_i prod_{j≠i} d_j`。
    pub cp_rank_upper_bound: u64,
    /// 多线（Tucker）秩上界（逐模 = `d_i`）。
    pub multilinear_rank_bounds: Vec<u32>,
    /// 矩阵情形的 Eckart–Young 最优性是否成立（张量情形恒为 false）。
    pub eckart_young_optimal: bool,
    /// 张量秩是否 NP-hard（发表结论）。
    pub tensor_rank_nphard: bool,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// CP 秩上界 `min_i prod_{j≠i} d_j`。
pub fn cp_rank_upper_bound(dims: &[u32]) -> Result<u64, TensorRankError> {
    if dims.len() < 2 {
        return Err(TensorRankError::undetermined(
            "dims_too_few: 张量至少需要 2 个模",
        ));
    }
    if dims.iter().any(|&d| d == 0) {
        return Err(TensorRankError::undetermined(
            "zero_dim: 维数为 0 的张量退化",
        ));
    }
    let total: u64 = dims.iter().map(|&d| d as u64).product();
    Ok(dims
        .iter()
        .map(|&d| total / d as u64)
        .min()
        .unwrap_or(0))
}

/// 多线（Tucker）秩上界：逐模 ≤ `d_i`。
pub fn multilinear_rank_bounds(dims: &[u32]) -> Vec<u32> {
    dims.to_vec()
}

/// 由请求产出张量秩读数（含 no-go）。
pub fn evaluate_tensorrank(request: &TensorRankRequest) -> Result<TensorRank, TensorRankError> {
    let upper = cp_rank_upper_bound(&request.dims)?;
    let mut reading = TensorRank {
        schema: SCHEMA_TENSORRANK.into(),
        dims: request.dims.clone(),
        cp_rank_upper_bound: upper,
        multilinear_rank_bounds: multilinear_rank_bounds(&request.dims),
        eckart_young_optimal: false,
        tensor_rank_nphard: true,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "tensor_rank_bounds",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式张量形状上的秩上界与 no-go 语义；不计算精确秩",
        }),
    };
    if request.request_cp_rank || request.request_border_rank {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "tensor_rank_nphard: 精确 CP/border rank 一般不可高效计算（Håstad；Hillar–Lim）⇒ 停在界与 undetermined".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn tensorrank_request_schema() -> &'static str {
    SCHEMA_TENSORRANK_REQUEST
}
