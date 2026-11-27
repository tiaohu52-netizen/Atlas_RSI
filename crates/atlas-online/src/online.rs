//! 在线学习的遗憾界（K 系列 K48 裁决接入）。
//!
//! K48 的裁决是 `边`：对象是「给定显式轮数与损失范围，在线学习遗憾界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Hedge 型 `O(√(T log N))` 与跟随正则化 leader 的 `O(√T)` 是标准结果；**精确常数依赖学习率调度** ⇒ 只登记 leading 阶。与 K8（学习理论界）相邻但不同：K8 是统计泛化界，K48 是在线遗憾。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ONLINE_REQUEST, SCHEMA_ONLINE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OnlineError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl OnlineError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { OnlineError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { OnlineError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { OnlineError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            OnlineError::Missing(r) | OnlineError::Undetermined(r) | OnlineError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.online_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OnlineRequest {
    /// 规模参数。
    pub n: u32,

    /// 轮数。
    pub t: u32,

    /// 专家数。
    pub n_experts: u32,
}

/// 读数（产物 `atlas.online/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Online {
    /// 产物 schema 标识。
    pub schema: String,
    /// Hedge 型遗憾界（leading 阶）。
    pub hedge_bound: f64,

    /// FTRL 型遗憾界。
    pub ftrl_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// Hedge 型遗憾界 `√(T·log N)`：数学定义唯一来源是公式 `online_hedge_bound`，生产路径经求值器取值。
pub fn hedge_bound(t: u32, n_experts: u32) -> Result<f64, OnlineError> {
    if n_experts < 2 {
        return Err(OnlineError::undetermined("n_experts_invalid: 专家数必须 ≥ 2"));
    }
    eval_scalar(
        "online_hedge_bound",
        &[
            atlas_formula::Value::Scalar(t as f64),
            atlas_formula::Value::Scalar(n_experts as f64),
        ],
    )
}

/// FTRL 型遗憾界 `√T`：数学定义唯一来源是公式 `online_ftrl_bound`，生产路径经求值器取值。
pub fn ftrl_bound(t: u32) -> Result<f64, OnlineError> {
    eval_scalar(
        "online_ftrl_bound",
        &[atlas_formula::Value::Scalar(t as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OnlineError> {
    atlas_compute::eval_scalar(name, args).map_err(OnlineError::from)
}

impl From<atlas_compute::ExecFailure> for OnlineError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OnlineError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &OnlineRequest) -> Result<(), OnlineError> {
    if request.n == 0 {
        return Err(OnlineError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_online(request: &OnlineRequest) -> Result<Online, OnlineError> {
    validate(request)?;
    let hedge = hedge_bound(request.t, request.n_experts)?;
    let ftrl = ftrl_bound(request.t)?;
    let reading = Online {
        schema: SCHEMA_ONLINE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "online_learning_regret",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "hedge_bound": "online_hedge_bound",
                "ftrl_bound": "online_ftrl_bound",
            },
            "note": "显式 T/N 上的在线遗憾界；不执行在线学习",
        }),
        hedge_bound: hedge,
        ftrl_bound: ftrl,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn online_request_schema() -> &'static str { SCHEMA_ONLINE_REQUEST }
