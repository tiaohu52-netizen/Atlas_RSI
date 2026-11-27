//! 数值优化的 Oracle 复杂度下界（K 系列 K46 裁决接入）。
//!
//! K46 的裁决是 `schema`：对象是「给定显式维度、精度与光滑性，凸优化的 Oracle 复杂度下界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 一阶 Oracle 的下界 `Ω(1/ε²)`（非光滑凸）与 `Ω(√κ·log(1/ε))`（光滑强凸，Nesterov）是标准结果；**高阶 Oracle 的下界依赖张量阶** ⇒ 只登记一阶。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ORACLE_REQUEST, SCHEMA_ORACLE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OracleError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl OracleError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { OracleError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { OracleError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { OracleError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            OracleError::Missing(r) | OracleError::Undetermined(r) | OracleError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.oracle_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OracleRequest {
    /// 规模参数。
    pub n: u32,

    /// 精度。
    pub epsilon: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 条件数（缺省不报光滑下界）。
    pub kappa: Option<f64>,
}

/// 读数（产物 `atlas.oracle/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Oracle {
    /// 产物 schema 标识。
    pub schema: String,
    /// 非光滑凸下界。
    pub nonsmooth_lower_bound: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 光滑强凸下界（若给 κ）。
    pub smooth_lower_bound: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 非光滑凸一阶 Oracle 下界 `1/ε²`：数学定义唯一来源是公式 `oracle_nonsmooth`，生产路径经求值器取值。
pub fn nonsmooth_lower_bound(epsilon: f64) -> Result<f64, OracleError> {
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(OracleError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    eval_scalar(
        "oracle_nonsmooth",
        &[atlas_formula::Value::Scalar(epsilon)],
    )
}

/// 光滑强凸一阶 Oracle 下界 `√κ·log(1/ε)`：数学定义唯一来源是公式 `oracle_smooth`，生产路径经求值器取值。
pub fn smooth_lower_bound(kappa: f64, epsilon: f64) -> Result<f64, OracleError> {
    if !(kappa >= 1.0) || !kappa.is_finite() {
        return Err(OracleError::undetermined("kappa_invalid: κ 必须 ≥ 1"));
    }
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(OracleError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    eval_scalar(
        "oracle_smooth",
        &[
            atlas_formula::Value::Scalar(kappa),
            atlas_formula::Value::Scalar(epsilon),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OracleError> {
    atlas_compute::eval_scalar(name, args).map_err(OracleError::from)
}

impl From<atlas_compute::ExecFailure> for OracleError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OracleError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &OracleRequest) -> Result<(), OracleError> {
    if request.n == 0 {
        return Err(OracleError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_oracle(request: &OracleRequest) -> Result<Oracle, OracleError> {
    validate(request)?;
    let nonsmooth = nonsmooth_lower_bound(request.epsilon)?;
    let smooth = match request.kappa {
        Some(k) => Some(smooth_lower_bound(k, request.epsilon)?),
        None => None,
    };
    let reading = Oracle {
        schema: SCHEMA_ORACLE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "oracle_complexity_lower_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "nonsmooth_lower_bound": "oracle_nonsmooth",
                "smooth_lower_bound": "oracle_smooth",
            },
            "note": "显式 n/ε/κ 上的 Oracle 下界；不执行优化",
        }),
        nonsmooth_lower_bound: nonsmooth,
        smooth_lower_bound: smooth,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn oracle_request_schema() -> &'static str { SCHEMA_ORACLE_REQUEST }
