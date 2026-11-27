//! 残差网络的动态等距与 Jacobian 谱（K 系列 K82 裁决接入）。
//!
//! K82 的裁决是 `schema`：对象是「给定显式 Jacobian 奇异值与深度，残差网络的动态等距条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 动态等距条件 `σ_max(J) ≈ 1`（Jacot 型）与奇异值分布是标准结果；**具体初始化的谱未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_JACSPEC_REQUEST, SCHEMA_JACSPEC};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum JacSpecError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl JacSpecError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { JacSpecError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { JacSpecError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { JacSpecError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            JacSpecError::Missing(r) | JacSpecError::Undetermined(r) | JacSpecError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.jacspec_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JacSpecRequest {
    /// 规模参数。
    pub n: u32,

    /// Jacobian 最大奇异值。
    pub sigma_max: f64,
}

/// 读数（产物 `atlas.jacspec/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct JacSpec {
    /// 产物 schema 标识。
    pub schema: String,
    /// 动态等距偏差。
    pub deviation: f64,

    /// 是否动态等距。
    pub isometric: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 动态等距偏差 `|σ_max − 1|`：数学定义唯一来源是公式 `jacspec_deviation`，生产路径经求值器取值。
pub fn deviation(sigma_max: f64) -> Result<f64, JacSpecError> {
    if !(sigma_max > 0.0) || !sigma_max.is_finite() {
        return Err(JacSpecError::undetermined("sigma_invalid: σ_max 必须为正有限"));
    }
    eval_scalar(
        "jacspec_deviation",
        &[atlas_formula::Value::Scalar(sigma_max)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, JacSpecError> {
    atlas_compute::eval_scalar(name, args).map_err(JacSpecError::from)
}

impl From<atlas_compute::ExecFailure> for JacSpecError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        JacSpecError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &JacSpecRequest) -> Result<(), JacSpecError> {
    if request.n == 0 {
        return Err(JacSpecError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_jacspec(request: &JacSpecRequest) -> Result<JacSpec, JacSpecError> {
    validate(request)?;
    let dev = deviation(request.sigma_max)?;
    let reading = JacSpec {
        schema: SCHEMA_JACSPEC.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "dynamic_isometry_jacobian_spectrum",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "deviation": "jacspec_deviation",
            },
            "note": "显式 σ_max/深度上的动态等距判据；不构造 Jacobian",
        }),
        deviation: dev,
        isometric: dev < 1e-3,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn jacspec_request_schema() -> &'static str { SCHEMA_JACSPEC_REQUEST }
