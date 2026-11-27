//! 在线学习的遗憾界（ML 理论轴）（K 系列 K84 裁决接入）。
//!
//! K84 的裁决是 `边`：对象是「给定显式轮数与专家数，在线学习的遗憾界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Hedge/FTRL 型 `O(√(T log N))` 是标准结果；与 **K48**（算法轴在线遗憾）同一族但落点不同（ML 理论 vs 算法），本项登记在 `learning` 组件。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_REGRET_REQUEST, SCHEMA_REGRET};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RegretError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RegretError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RegretError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RegretError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RegretError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RegretError::Missing(r) | RegretError::Undetermined(r) | RegretError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.regret_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegretRequest {
    /// 规模参数。
    pub n: u32,

    /// 轮数。
    pub t: u32,

    /// 专家数。
    pub n_experts: u32,
}

/// 读数（产物 `atlas.regret/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Regret {
    /// 产物 schema 标识。
    pub schema: String,
    /// 遗憾界（leading 阶）。
    pub regret_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 遗憾界 `√(T·log N)`：数学定义唯一来源是公式 `regret_leading`，生产路径经求值器取值。
pub fn regret_bound(t: u32, n_experts: u32) -> Result<f64, RegretError> {
    if n_experts < 2 {
        return Err(RegretError::undetermined("n_experts_invalid: 专家数必须 ≥ 2"));
    }
    eval_scalar(
        "regret_leading",
        &[
            atlas_formula::Value::Scalar(t as f64),
            atlas_formula::Value::Scalar(n_experts as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RegretError> {
    atlas_compute::eval_scalar(name, args).map_err(RegretError::from)
}

impl From<atlas_compute::ExecFailure> for RegretError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RegretError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RegretRequest) -> Result<(), RegretError> {
    if request.n == 0 {
        return Err(RegretError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_regret(request: &RegretRequest) -> Result<Regret, RegretError> {
    validate(request)?;
    let reading = Regret {
        schema: SCHEMA_REGRET.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "online_regret_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "regret_bound": "regret_leading",
            },
            "note": "显式 T/N 上的遗憾界；不训练",
        }),
        regret_bound: regret_bound(request.t, request.n_experts)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn regret_request_schema() -> &'static str { SCHEMA_REGRET_REQUEST }
