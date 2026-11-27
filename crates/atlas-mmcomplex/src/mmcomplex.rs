//! 矩阵乘法的算术复杂度与快速算法（K 系列 K14 裁决接入）。
//!
//! K14 的裁决是 `schema`：对象是「给定 `n`，Strassen / 群论算法的算术代价、指数 `ω` 的
//! 当前最好上界与下界能否闭式给出，并分析快速算法的数值稳定性代价」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的矩阵阶 `n`。本模块不读 payload，不加载任何模型，不执行矩阵乘法。
//!
//! # 诚实边界
//!
//! `ω ≤ 2.3728596` 是 Alman–Vassilevska Williams（2021）的**已发表上界数据**，不是本模块
//! 证明的结论；快速算法的后向误差增长因子是 **Higham（1990）** 的多项式因子（标准算法为
//! 常数）。`n < 1` ⇒ `undetermined`。与 **K5**（给定稠密算子的 FLOPs）不混：本模块是
//! **算术复杂度理论**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MMCOMPLEX, SCHEMA_MMCOMPLEX_REQUEST};

/// 当前最好的矩阵乘法指数上界（Alman–Vassilevska Williams 2021）。
pub const OMEGA_BEST_KNOWN: f64 = 2.3728596;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MmComplexError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 的实际 matmul 应用。
    NeedsBackend(String),
}

impl MmComplexError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MmComplexError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MmComplexError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MmComplexError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MmComplexError::Missing(reason)
            | MmComplexError::Undetermined(reason)
            | MmComplexError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.mmcomplex_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MmComplexRequest {
    /// 矩阵阶 `n`。
    pub n: u32,
}

/// 读数（产物 `atlas.mmcomplex/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MmComplex {
    /// 产物 schema 标识。
    pub schema: String,
    /// 矩阵阶。
    pub n: u32,
    /// 经典算法乘法代价 `2n³`。
    pub classical_flops: f64,
    /// Strassen 运算量级 `n^{log₂7}`。
    pub strassen_order: f64,
    /// Strassen 指数 `log₂7`。
    pub strassen_exponent: f64,
    /// 当前最好的指数上界 `ω`（发表数据）。
    pub omega_best_known: f64,
    /// Strassen 后向误差增长因子（相对标准算法的多项式因子）。
    pub strassen_error_factor: f64,
    /// 快速/经典运算比。
    pub speedup_ratio: f64,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MmComplexError> {
    atlas_compute::eval_scalar(name, args).map_err(MmComplexError::from)
}

impl From<atlas_compute::ExecFailure> for MmComplexError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MmComplexError::Undetermined(failure.reason().to_string())
    }
}

/// 经典矩阵乘法乘法代价 `2n³`：数学定义唯一来源是公式 `mm_classical_flops`。
pub fn classical_flops(n: u32) -> Result<f64, MmComplexError> {
    if n < 1 {
        return Err(MmComplexError::undetermined(format!(
            "n_invalid: n = {n} 必须 ≥ 1"
        )));
    }
    eval_scalar("mm_classical_flops", &[atlas_formula::Value::Scalar(n as f64)])
}

/// Strassen 指数 `log₂7`：数学定义唯一来源是公式 `mm_strassen_exponent`。
pub fn strassen_exponent() -> Result<f64, MmComplexError> {
    eval_scalar("mm_strassen_exponent", &[])
}

/// Strassen 运算量级 `n^{log₂7}`：数学定义唯一来源是公式 `mm_strassen_order`。
pub fn strassen_order(n: u32) -> Result<f64, MmComplexError> {
    if n < 1 {
        return Err(MmComplexError::undetermined(format!(
            "n_invalid: n = {n} 必须 ≥ 1（log n 的定义域）"
        )));
    }
    eval_scalar("mm_strassen_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// Strassen 后向误差增长因子（Higham 1990 的多项式因子，领先项为 `n`）：
/// 数学定义唯一来源是公式 `mm_strassen_error_factor`；精确常数未登记。
pub fn strassen_error_factor(n: u32) -> Result<f64, MmComplexError> {
    if n < 1 {
        return Err(MmComplexError::undetermined(format!(
            "n_invalid: n = {n} 必须 ≥ 1"
        )));
    }
    eval_scalar(
        "mm_strassen_error_factor",
        &[atlas_formula::Value::Scalar(n as f64)],
    )
}

/// 由请求产出矩阵乘法复杂度读数。
pub fn evaluate_mmcomplex(request: &MmComplexRequest) -> Result<MmComplex, MmComplexError> {
    if request.n < 1 {
        return Err(MmComplexError::undetermined(format!(
            "n_invalid: n = {} 必须 ≥ 1",
            request.n
        )));
    }
    let classical = classical_flops(request.n)?;
    let strassen = strassen_order(request.n)?;
    let exponent = strassen_exponent()?;
    let error_factor = strassen_error_factor(request.n)?;
    let speedup = eval_scalar(
        "mm_speedup_ratio",
        &[
            atlas_formula::Value::Scalar(strassen),
            atlas_formula::Value::Scalar(classical),
        ],
    )?;
    Ok(MmComplex {
        schema: SCHEMA_MMCOMPLEX.into(),
        n: request.n,
        classical_flops: classical,
        strassen_order: strassen,
        strassen_exponent: exponent,
        omega_best_known: OMEGA_BEST_KNOWN,
        strassen_error_factor: error_factor,
        speedup_ratio: speedup,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "matrix_multiplication_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "classical_flops": "mm_classical_flops",
                "strassen_order": "mm_strassen_order",
                "strassen_exponent": "mm_strassen_exponent",
                "strassen_error_factor": "mm_strassen_error_factor",
                "speedup_ratio": "mm_speedup_ratio",
            },
            "note": "显式 n 上的算术复杂度数据；ω 上界为发表数据（常量，不是公式），不执行矩阵乘法",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn mmcomplex_request_schema() -> &'static str {
    SCHEMA_MMCOMPLEX_REQUEST
}
