//! 随机特征注意力的近似误差界（K 系列 K76 裁决接入）。
//!
//! K76 的裁决是 `schema`：对象是「给定显式特征维数与样本数，随机特征注意力的近似误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 随机特征近似核的误差 `O(1/√D)`（D 为特征维数，Rahimi–Recht）与 JL 型界是标准结果；**注意力的 softmax 非线性未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_RFF_REQUEST, SCHEMA_RFF};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RffError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RffError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RffError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RffError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RffError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RffError::Missing(r) | RffError::Undetermined(r) | RffError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.rff_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RffRequest {
    /// 规模参数。
    pub n: u32,

    /// 特征维数。
    pub features: u32,
}

/// 读数（产物 `atlas.rff/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Rff {
    /// 产物 schema 标识。
    pub schema: String,
    /// 近似误差（leading 阶）。
    pub error_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 随机特征误差 `1/√D`：数学定义唯一来源是公式 `rff_error`，生产路径经求值器取值。
pub fn error_bound(features: u32) -> Result<f64, RffError> {
    if features == 0 {
        return Err(RffError::undetermined("features_zero: 特征维数必须 ≥ 1"));
    }
    eval_scalar("rff_error", &[atlas_formula::Value::Scalar(features as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RffError> {
    atlas_compute::eval_scalar(name, args).map_err(RffError::from)
}

impl From<atlas_compute::ExecFailure> for RffError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RffError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RffRequest) -> Result<(), RffError> {
    if request.n == 0 {
        return Err(RffError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_rff(request: &RffRequest) -> Result<Rff, RffError> {
    validate(request)?;
    let reading = Rff {
        schema: SCHEMA_RFF.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "random_feature_attention_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "error_bound": "rff_error",
            },
            "note": "显式 D/n 上的随机特征误差；不构造特征",
        }),
        error_bound: error_bound(request.features)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn rff_request_schema() -> &'static str { SCHEMA_RFF_REQUEST }
