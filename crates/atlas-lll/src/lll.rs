//! 格基约化与 LLL 算法的逼近界（K 系列 K22 裁决接入）。
//!
//! K22 的裁决是 `schema`：对象是「给定显式格基 `B`，LLL/BKZ 约化后的基质量（正交性缺陷、
//! 第一逐次极小逼近因子）能否由 `2^{(n−1)/2}` 型界闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的格维数与块大小。本模块不读 payload，不加载任何模型，不执行格约化。
//!
//! # 诚实边界
//!
//! LLL 的 `‖b₁‖ ≤ 2^{(n−1)/2} λ₁(L)` 与正交性缺陷 `∏‖b_i‖/det(L) ≤ 2^{n(n−1)/4}` 是
//! Lenstra–Lenstra–Lovász 的标准结果；**BKZ 的块大小依赖是启发式（GSA）**，未登记为定理，
//! 请求 BKZ ⇒ `undetermined(bkz_heuristic_not_registered)`。`n < 2` ⇒ `undetermined`。
//! 与 **M11**（逻辑可判定）、**M10**（整数格标准形）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_LLL, SCHEMA_LLL_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum LllError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 的格基。
    NeedsBackend(String),
}

impl LllError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LllError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LllError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LllError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            LllError::Missing(reason)
            | LllError::Undetermined(reason)
            | LllError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.lll_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LllRequest {
    /// 格维数 `n`。
    pub n: u32,
    /// 是否请求 BKZ（会 `undetermined`）。
    #[serde(default)]
    pub request_bkz: bool,
}

/// 读数（产物 `atlas.lll/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Lll {
    /// 产物 schema 标识。
    pub schema: String,
    /// 格维数。
    pub n: u32,
    /// 第一逐次极小逼近因子上界 `2^{(n−1)/2}`。
    pub approximation_factor_bound: f64,
    /// 正交性缺陷上界 `2^{n(n−1)/4}`。
    pub orthogonality_defect_bound: f64,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 第一逐次极小逼近因子上界 `2^{(n−1)/2}`：数学定义唯一来源是公式 `lll_approximation_factor`，生产路径经求值器取值。
pub fn approximation_factor_bound(n: u32) -> Result<f64, LllError> {
    if n < 2 {
        return Err(LllError::undetermined(format!(
            "n_too_small: n = {n} < 2 ⇒ LLL 逼近界退化"
        )));
    }
    eval_scalar(
        "lll_approximation_factor",
        &[atlas_formula::Value::Scalar(n as f64)],
    )
}

/// 正交性缺陷上界 `2^{n(n−1)/4}`：数学定义唯一来源是公式 `lll_orthogonality_defect`，生产路径经求值器取值。
pub fn orthogonality_defect_bound(n: u32) -> Result<f64, LllError> {
    if n < 2 {
        return Err(LllError::undetermined(format!(
            "n_too_small: n = {n} < 2 ⇒ 正交性缺陷界退化"
        )));
    }
    eval_scalar(
        "lll_orthogonality_defect",
        &[atlas_formula::Value::Scalar(n as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LllError> {
    atlas_compute::eval_scalar(name, args).map_err(LllError::from)
}

impl From<atlas_compute::ExecFailure> for LllError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LllError::Undetermined(failure.reason().to_string())
    }
}

/// 由请求产出 LLL 逼近界读数。
pub fn evaluate_lll(request: &LllRequest) -> Result<Lll, LllError> {
    let factor = approximation_factor_bound(request.n)?;
    let defect = orthogonality_defect_bound(request.n)?;
    let mut reading = Lll {
        schema: SCHEMA_LLL.into(),
        n: request.n,
        approximation_factor_bound: factor,
        orthogonality_defect_bound: defect,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "lattice_reduction_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "approximation_factor_bound": "lll_approximation_factor",
                "orthogonality_defect_bound": "lll_orthogonality_defect",
            },
            "note": "显式格维数上的 LLL 逼近界；不执行格约化",
        }),
    };
    if request.request_bkz {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "bkz_heuristic_not_registered: BKZ 的块大小依赖是启发式（GSA），未登记为定理".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn lll_request_schema() -> &'static str {
    SCHEMA_LLL_REQUEST
}
