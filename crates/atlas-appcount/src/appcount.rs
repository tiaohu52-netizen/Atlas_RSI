//! 近似计数与随机采样（K 系列 K51 裁决接入）。
//!
//! K51 的裁决是 `schema`：对象是「给定显式精度与置信度，近似计数的样本量与误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 近似计数的 `(ε,δ)` 样本量 `O(1/(ε²δ))`（Stockmeyer/Jerrum–Valiant–Vazirani 型）是标准结果；**精确常数依赖哈希族** ⇒ 只登记 leading 阶。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_APPCOUNT_REQUEST, SCHEMA_APPCOUNT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AppCountError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl AppCountError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { AppCountError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { AppCountError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { AppCountError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            AppCountError::Missing(r) | AppCountError::Undetermined(r) | AppCountError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.appcount_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AppCountRequest {
    /// 规模参数。
    pub n: u32,

    /// 相对精度。
    pub epsilon: f64,

    /// 失败概率。
    pub delta: f64,
}

/// 读数（产物 `atlas.appcount/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AppCount {
    /// 产物 schema 标识。
    pub schema: String,
    /// 样本量（leading 阶）。
    pub sample_size: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 近似计数样本量 `1/(ε²δ)`：数学定义唯一来源是公式 `appcount_sample_size`，生产路径经求值器取值。
pub fn sample_size(epsilon: f64, delta: f64) -> Result<f64, AppCountError> {
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(AppCountError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    if !(delta > 0.0) || !(delta < 1.0) || !delta.is_finite() {
        return Err(AppCountError::undetermined("delta_invalid: δ 必须在 (0,1)"));
    }
    eval_scalar(
        "appcount_sample_size",
        &[
            atlas_formula::Value::Scalar(epsilon),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AppCountError> {
    atlas_compute::eval_scalar(name, args).map_err(AppCountError::from)
}

impl From<atlas_compute::ExecFailure> for AppCountError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AppCountError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &AppCountRequest) -> Result<(), AppCountError> {
    if request.n == 0 {
        return Err(AppCountError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_appcount(request: &AppCountRequest) -> Result<AppCount, AppCountError> {
    validate(request)?;
    let size = sample_size(request.epsilon, request.delta)?;
    let reading = AppCount {
        schema: SCHEMA_APPCOUNT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "approximate_counting_sample",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "sample_size": "appcount_sample_size",
            },
            "note": "显式 ε/δ 上的样本量 leading 阶；不执行计数",
        }),
        sample_size: size,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn appcount_request_schema() -> &'static str { SCHEMA_APPCOUNT_REQUEST }
