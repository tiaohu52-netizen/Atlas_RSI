//! 近似算法与松弛的近似比、积分间隙、对偶证书（K 系列 K42 裁决接入）。
//!
//! K42 的裁决是 `schema`：对象是「给定显式 LP/IP 最优值与对偶证书，近似比与积分间隙能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 近似比 approx/opt 与积分间隙 ip_opt/lp_opt 是定义性闭式量；对偶证书的构造需要 LP 数据 ⇒ 只接受显式声明。与 M12、M25 不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_APPROXRATIO_REQUEST, SCHEMA_APPROXRATIO};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ApproxRatioError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ApproxRatioError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ApproxRatioError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ApproxRatioError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ApproxRatioError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ApproxRatioError::Missing(r) | ApproxRatioError::Undetermined(r) | ApproxRatioError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.approxratio_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApproxRatioRequest {
    /// 规模参数。
    pub n: u32,

    /// 近似解目标值。
    pub approx: f64,

    /// 最优目标值。
    pub opt: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 整数规划最优值（缺省不报积分间隙）。
    pub ip_opt: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// LP 松弛最优值（缺省不报积分间隙）。
    pub lp_opt: Option<f64>,
}

/// 读数（产物 `atlas.approxratio/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ApproxRatio {
    /// 产物 schema 标识。
    pub schema: String,
    /// 近似比。
    pub ratio: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 积分间隙（若两者都给）。
    pub integrality_gap: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 近似比 `approx/opt`：数学定义唯一来源是公式 `approxratio_ratio`，生产路径经求值器取值。
pub fn approximation_ratio(approx: f64, opt: f64) -> Result<f64, ApproxRatioError> {
    if !opt.is_finite() || !approx.is_finite() || opt == 0.0 {
        return Err(ApproxRatioError::undetermined("opt_invalid: 最优值必须非零有限"));
    }
    eval_scalar(
        "approxratio_ratio",
        &[
            atlas_formula::Value::Scalar(approx),
            atlas_formula::Value::Scalar(opt),
        ],
    )
}

/// 积分间隙 `ip_opt/lp_opt`：数学定义唯一来源是公式 `approxratio_integrality_gap`，生产路径经求值器取值。
pub fn integrality_gap(ip_opt: f64, lp_opt: f64) -> Result<f64, ApproxRatioError> {
    if !lp_opt.is_finite() || !ip_opt.is_finite() || lp_opt == 0.0 {
        return Err(ApproxRatioError::undetermined("lp_opt_invalid: LP 最优值必须非零有限"));
    }
    eval_scalar(
        "approxratio_integrality_gap",
        &[
            atlas_formula::Value::Scalar(ip_opt),
            atlas_formula::Value::Scalar(lp_opt),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ApproxRatioError> {
    atlas_compute::eval_scalar(name, args).map_err(ApproxRatioError::from)
}

impl From<atlas_compute::ExecFailure> for ApproxRatioError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ApproxRatioError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &ApproxRatioRequest) -> Result<(), ApproxRatioError> {
    if request.n == 0 {
        return Err(ApproxRatioError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_approxratio(request: &ApproxRatioRequest) -> Result<ApproxRatio, ApproxRatioError> {
    validate(request)?;
    let ratio = approximation_ratio(request.approx, request.opt)?;
    let gap = match (request.ip_opt, request.lp_opt) {
        (Some(ip), Some(lp)) => Some(integrality_gap(ip, lp)?),
        _ => None,
    };
    let reading = ApproxRatio {
        schema: SCHEMA_APPROXRATIO.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "approximation_ratio_and_integrality_gap",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "ratio": "approxratio_ratio",
                "integrality_gap": "approxratio_integrality_gap",
            },
            "note": "显式最优值上的近似比与积分间隙；不求解 LP/IP",
        }),
        ratio: ratio,
        integrality_gap: gap,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn approxratio_request_schema() -> &'static str { SCHEMA_APPROXRATIO_REQUEST }
