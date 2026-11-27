//! NTK / 梯度流动力学的核谱（K 系列 K80 裁决接入）。
//!
//! K80 的裁决是 `schema`：对象是「给定显式核特征值与训练步数，NTK 梯度流的收敛率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! NTK 梯度流的指数收敛 `exp(−λ_min·t)`（λ_min 为核最小特征值）是标准结果；**有限宽修正未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_NTK_REQUEST, SCHEMA_NTK};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum NtkError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl NtkError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { NtkError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { NtkError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { NtkError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            NtkError::Missing(r) | NtkError::Undetermined(r) | NtkError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.ntk_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NtkRequest {
    /// 规模参数。
    pub n: u32,

    /// 核最小特征值。
    pub lambda_min: f64,

    /// 训练时间。
    pub t: f64,
}

/// 读数（产物 `atlas.ntk/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Ntk {
    /// 产物 schema 标识。
    pub schema: String,
    /// 指数收敛因子。
    pub convergence_factor: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// NTK 指数收敛 `exp(−λ_min·t)`：数学定义唯一来源是公式 `ntk_convergence`，生产路径经求值器取值。
pub fn convergence_factor(lambda_min: f64, t: f64) -> Result<f64, NtkError> {
    if !(lambda_min > 0.0) || !lambda_min.is_finite() {
        return Err(NtkError::undetermined("lambda_invalid: λ_min 必须为正有限"));
    }
    if !(t >= 0.0) || !t.is_finite() {
        return Err(NtkError::undetermined("t_invalid: t 必须非负有限"));
    }
    eval_scalar(
        "ntk_convergence",
        &[
            atlas_formula::Value::Scalar(lambda_min),
            atlas_formula::Value::Scalar(t),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, NtkError> {
    atlas_compute::eval_scalar(name, args).map_err(NtkError::from)
}

impl From<atlas_compute::ExecFailure> for NtkError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        NtkError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &NtkRequest) -> Result<(), NtkError> {
    if request.n == 0 {
        return Err(NtkError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_ntk(request: &NtkRequest) -> Result<Ntk, NtkError> {
    validate(request)?;
    let factor = convergence_factor(request.lambda_min, request.t)?;
    let reading = Ntk {
        schema: SCHEMA_NTK.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "ntk_gradient_flow_spectrum",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "convergence_factor": "ntk_convergence",
            },
            "note": "显式 λ/t 上的 NTK 收敛率；不训练",
        }),
        convergence_factor: factor,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn ntk_request_schema() -> &'static str { SCHEMA_NTK_REQUEST }
