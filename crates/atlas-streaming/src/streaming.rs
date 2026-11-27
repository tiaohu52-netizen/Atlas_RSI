//! 在线/流式算法的空间下界与竞争比（K 系列 K43 裁决接入）。
//!
//! K43 的裁决是 `schema`：对象是「给定显式问题规模与精度，流式算法的空间下界与竞争比能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! heavy hitter 的空间下界 `Ω(1/ε)` 与竞争比 `alg/opt` 是定义性闭式量；**具体下界的常数依赖规约** ⇒ 只登记 leading 阶。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_STREAMING_REQUEST, SCHEMA_STREAMING};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum StreamingError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl StreamingError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { StreamingError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { StreamingError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { StreamingError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            StreamingError::Missing(r) | StreamingError::Undetermined(r) | StreamingError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.streaming_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamingRequest {
    /// 规模参数。
    pub n: u32,

    /// 精度参数。
    pub epsilon: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 算法代价（缺省不报竞争比）。
    pub alg: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 最优代价（缺省不报竞争比）。
    pub opt: Option<f64>,
}

/// 读数（产物 `atlas.streaming/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Streaming {
    /// 产物 schema 标识。
    pub schema: String,
    /// heavy hitter 空间下界（leading 阶）。
    pub heavy_hitter_space: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 竞争比（若两者都给）。
    pub competitive_ratio: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// heavy hitter 空间下界（leading 阶 `1/ε`）：数学定义唯一来源是公式
/// `streaming_heavy_hitter_space`，生产路径经求值器取值。
pub fn heavy_hitter_space(epsilon: f64) -> Result<f64, StreamingError> {
    if !(epsilon > 0.0) || !epsilon.is_finite() {
        return Err(StreamingError::undetermined("epsilon_invalid: ε 必须为正有限"));
    }
    eval_scalar(
        "streaming_heavy_hitter_space",
        &[atlas_formula::Value::Scalar(epsilon)],
    )
}

/// 竞争比 `alg/opt`：数学定义唯一来源是公式 `streaming_competitive_ratio`，生产路径经求值器取值。
pub fn competitive_ratio(alg: f64, opt: f64) -> Result<f64, StreamingError> {
    if !alg.is_finite() || !opt.is_finite() || opt == 0.0 {
        return Err(StreamingError::undetermined("opt_invalid: 最优代价必须非零有限"));
    }
    eval_scalar(
        "streaming_competitive_ratio",
        &[
            atlas_formula::Value::Scalar(alg),
            atlas_formula::Value::Scalar(opt),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, StreamingError> {
    atlas_compute::eval_scalar(name, args).map_err(StreamingError::from)
}

impl From<atlas_compute::ExecFailure> for StreamingError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        StreamingError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &StreamingRequest) -> Result<(), StreamingError> {
    if request.n == 0 {
        return Err(StreamingError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_streaming(request: &StreamingRequest) -> Result<Streaming, StreamingError> {
    validate(request)?;
    let space = heavy_hitter_space(request.epsilon)?;
    let ratio = match (request.alg, request.opt) {
        (Some(a), Some(o)) => Some(competitive_ratio(a, o)?),
        _ => None,
    };
    let reading = Streaming {
        schema: SCHEMA_STREAMING.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "streaming_space_and_competitive_ratio",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "heavy_hitter_space": "streaming_heavy_hitter_space",
                "competitive_ratio": "streaming_competitive_ratio",
            },
            "note": "显式 n/ε/alg/opt 上的空间下界与竞争比；不执行流式算法",
        }),
        heavy_hitter_space: space,
        competitive_ratio: ratio,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn streaming_request_schema() -> &'static str { SCHEMA_STREAMING_REQUEST }
