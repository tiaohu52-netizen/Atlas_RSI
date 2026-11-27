//! 动态与摊还分析（K 系列 K47 裁决接入）。
//!
//! K47 的裁决是 `schema`：对象是「给定显式操作序列与势函数参数，摊还代价与竞争比能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 势函数法的摊还代价 `Σc_i` 与聚合分析 `Σc_i/n` 是定义性闭量；**具体数据结构的最优势函数构造未登记** ⇒ 只接受显式操作代价。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_AMORTIZED_REQUEST, SCHEMA_AMORTIZED};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AmortizedError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl AmortizedError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { AmortizedError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { AmortizedError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { AmortizedError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            AmortizedError::Missing(r) | AmortizedError::Undetermined(r) | AmortizedError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.amortized_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmortizedRequest {
    /// 规模参数。
    pub n: u32,

    /// 操作代价总和。
    pub costs_sum: f64,
}

/// 读数（产物 `atlas.amortized/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Amortized {
    /// 产物 schema 标识。
    pub schema: String,
    /// 聚合摊还代价。
    pub aggregate_amortized: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 聚合摊还代价 `Σc_i / n`：数学定义唯一来源是公式 `amortized_aggregate`，生产路径经求值器取值。
pub fn aggregate_amortized(costs_sum: f64, n: u32) -> Result<f64, AmortizedError> {
    if !(costs_sum >= 0.0) || !costs_sum.is_finite() {
        return Err(AmortizedError::undetermined("costs_invalid: 代价总和必须非负有限"));
    }
    eval_scalar(
        "amortized_aggregate",
        &[
            atlas_formula::Value::Scalar(costs_sum),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AmortizedError> {
    atlas_compute::eval_scalar(name, args).map_err(AmortizedError::from)
}

impl From<atlas_compute::ExecFailure> for AmortizedError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AmortizedError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &AmortizedRequest) -> Result<(), AmortizedError> {
    if request.n == 0 {
        return Err(AmortizedError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_amortized(request: &AmortizedRequest) -> Result<Amortized, AmortizedError> {
    validate(request)?;
    let amortized = aggregate_amortized(request.costs_sum, request.n)?;
    let reading = Amortized {
        schema: SCHEMA_AMORTIZED.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "amortized_and_competitive",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "aggregate_amortized": "amortized_aggregate",
            },
            "note": "显式操作代价上的聚合/势函数摊还；不构造数据结构",
        }),
        aggregate_amortized: amortized,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn amortized_request_schema() -> &'static str { SCHEMA_AMORTIZED_REQUEST }
