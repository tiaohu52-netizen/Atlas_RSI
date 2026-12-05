//! 在线 softmax 的舍入误差累积界（K 系列 K72 裁决接入）。
//!
//! K72 的裁决是 `边`：对象是「给定显式维度与更新步数，在线 softmax 的舍入误差累积能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 在线 softmax 的误差随更新次数线性增长 `n·u`（与 K0 的归约误差同源但作用于 softmax 归一化）是标准结果；**分块重归一化的常数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ONLINESOFTMAX_REQUEST, SCHEMA_ONLINESOFTMAX};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OnlineSoftmaxError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl OnlineSoftmaxError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { OnlineSoftmaxError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { OnlineSoftmaxError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { OnlineSoftmaxError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            OnlineSoftmaxError::Missing(r) | OnlineSoftmaxError::Undetermined(r) | OnlineSoftmaxError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.onlinesoftmax_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OnlineSoftmaxRequest {
    /// 规模参数。
    pub n: u32,

    /// 更新步数。
    pub updates: u32,

    /// 单位舍入。
    pub unit_roundoff: f64,
}

/// 读数（产物 `atlas.onlinesoftmax/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OnlineSoftmax {
    /// 产物 schema 标识。
    pub schema: String,
    /// 舍入增长（leading 阶）。
    pub roundoff_growth: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 舍入增长 `n·u`：数学定义唯一来源是公式 `onlinesoftmax_roundoff`，生产路径经求值器取值。
pub fn roundoff_growth(updates: u32, unit_roundoff: f64) -> Result<f64, OnlineSoftmaxError> {
    if !(unit_roundoff > 0.0) || !unit_roundoff.is_finite() {
        return Err(OnlineSoftmaxError::undetermined("u_invalid: 单位舍入必须为正有限"));
    }
    eval_scalar(
        "onlinesoftmax_roundoff",
        &[
            atlas_formula::Value::Scalar(updates as f64),
            atlas_formula::Value::Scalar(unit_roundoff),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OnlineSoftmaxError> {
    atlas_compute::eval_scalar(name, args).map_err(OnlineSoftmaxError::from)
}

impl From<atlas_compute::ExecFailure> for OnlineSoftmaxError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OnlineSoftmaxError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &OnlineSoftmaxRequest) -> Result<(), OnlineSoftmaxError> {
    if request.n == 0 {
        return Err(OnlineSoftmaxError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_onlinesoftmax(request: &OnlineSoftmaxRequest) -> Result<OnlineSoftmax, OnlineSoftmaxError> {
    validate(request)?;
    let growth = roundoff_growth(request.updates, request.unit_roundoff)?;
    let reading = OnlineSoftmax {
        schema: SCHEMA_ONLINESOFTMAX.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "online_softmax_roundoff",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "roundoff_growth": "onlinesoftmax_roundoff",
            },
            "note": "显式 n/d 上的 softmax 舍入增长；不执行 softmax",
        }),
        roundoff_growth: growth,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn onlinesoftmax_request_schema() -> &'static str { SCHEMA_ONLINESOFTMAX_REQUEST }
