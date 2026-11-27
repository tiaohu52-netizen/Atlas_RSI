//! 随机游走的混合时间与谱隙（K 系列 K50 裁决接入）。
//!
//! K50 的裁决是 `schema`：对象是「给定显式转移矩阵的次大特征值，随机游走的混合时间与谱隙能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 谱隙 `γ = 1−λ₂` 与弛豫时间 `1/γ` 是标准结果；与 **K34**（Markov 链混合）相邻但不同：K34 是 Cheeger/conductance，K50 是纯谱隙。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_RWALK_REQUEST, SCHEMA_RWALK};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RwalkError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RwalkError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RwalkError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RwalkError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RwalkError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RwalkError::Missing(r) | RwalkError::Undetermined(r) | RwalkError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.rwalk_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RwalkRequest {
    /// 规模参数。
    pub n: u32,

    /// 次大特征值。
    pub lambda2: f64,
}

/// 读数（产物 `atlas.rwalk/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Rwalk {
    /// 产物 schema 标识。
    pub schema: String,
    /// 谱隙。
    pub spectral_gap: f64,

    /// 弛豫时间。
    pub relaxation_time: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 谱隙 `γ = 1 − λ₂`：数学定义唯一来源是公式 `rwalk_spectral_gap`，生产路径经求值器取值。
pub fn spectral_gap(lambda2: f64) -> Result<f64, RwalkError> {
    if !lambda2.is_finite() || lambda2 < 0.0 || lambda2 > 1.0 {
        return Err(RwalkError::undetermined("lambda2_invalid: λ₂ 必须在 [0,1]"));
    }
    eval_scalar("rwalk_spectral_gap", &[atlas_formula::Value::Scalar(lambda2)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RwalkError> {
    atlas_compute::eval_scalar(name, args).map_err(RwalkError::from)
}

impl From<atlas_compute::ExecFailure> for RwalkError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RwalkError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RwalkRequest) -> Result<(), RwalkError> {
    if request.n == 0 {
        return Err(RwalkError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_rwalk(request: &RwalkRequest) -> Result<Rwalk, RwalkError> {
    validate(request)?;
    let gap = spectral_gap(request.lambda2)?;
    // 弛豫时间 `1/γ` 同样经公式求值：λ₂ = 1 ⇒ γ = 0，求值器如实报除零 ⇒ Undetermined，
    // 不再把 `inf` 当读数输出。
    let relaxation = eval_scalar(
        "rwalk_relaxation_time",
        &[atlas_formula::Value::Scalar(request.lambda2)],
    )?;
    let reading = Rwalk {
        schema: SCHEMA_RWALK.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "random_walk_spectral_gap",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "spectral_gap": "rwalk_spectral_gap",
                "relaxation_time": "rwalk_relaxation_time",
            },
            "note": "显式 λ₂ 上的谱隙与弛豫时间；不执行随机游走",
        }),
        spectral_gap: gap,
        relaxation_time: relaxation,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn rwalk_request_schema() -> &'static str { SCHEMA_RWALK_REQUEST }
