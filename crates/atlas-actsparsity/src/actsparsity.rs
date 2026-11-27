//! 激活稀疏性与死神经元分数（K 系列 K81 裁决接入）。
//!
//! K81 的裁决是 `schema`：对象是「给定显式激活率与神经元数，激活稀疏性与死神经元分数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 激活稀疏性 `P(activation = 0)` 与死神经元分数 `P(永久为 0)` 是定义性闭量；**训练动力学依赖未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ACTSPARSITY_REQUEST, SCHEMA_ACTSPARSITY};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ActSparseError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ActSparseError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ActSparseError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ActSparseError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ActSparseError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ActSparseError::Missing(r) | ActSparseError::Undetermined(r) | ActSparseError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.actsparsity_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ActSparseRequest {
    /// 规模参数。
    pub n: u32,

    /// 激活率。
    pub activation_rate: f64,

    /// 神经元数。
    pub neurons: u32,
}

/// 读数（产物 `atlas.actsparsity/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActSparse {
    /// 产物 schema 标识。
    pub schema: String,
    /// 激活稀疏性。
    pub sparsity: f64,

    /// 死神经元期望数。
    pub dead_neuron_count: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 激活稀疏性 `1 − 激活率`：数学定义唯一来源是公式 `actsparsity_rate`，生产路径经求值器取值。
pub fn sparsity(activation_rate: f64) -> Result<f64, ActSparseError> {
    if !(0.0..=1.0).contains(&activation_rate) || !activation_rate.is_finite() {
        return Err(ActSparseError::undetermined("rate_invalid: 激活率必须在 [0,1]"));
    }
    eval_scalar("actsparsity_rate", &[atlas_formula::Value::Scalar(activation_rate)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ActSparseError> {
    atlas_compute::eval_scalar(name, args).map_err(ActSparseError::from)
}

impl From<atlas_compute::ExecFailure> for ActSparseError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ActSparseError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &ActSparseRequest) -> Result<(), ActSparseError> {
    if request.n == 0 {
        return Err(ActSparseError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_actsparsity(request: &ActSparseRequest) -> Result<ActSparse, ActSparseError> {
    validate(request)?;
    let sp = sparsity(request.activation_rate)?;
    let dead = eval_scalar(
        "actsparsity_dead_neurons",
        &[
            atlas_formula::Value::Scalar(sp),
            atlas_formula::Value::Scalar(request.neurons as f64),
        ],
    )?;
    let reading = ActSparse {
        schema: SCHEMA_ACTSPARSITY.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "activation_sparsity_dead_neurons",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "sparsity": "actsparsity_rate",
                "dead_neuron_count": "actsparsity_dead_neurons",
            },
            "note": "显式激活率/神经元数上的稀疏性读数；不训练",
        }),
        sparsity: sp,
        dead_neuron_count: dead,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn actsparsity_request_schema() -> &'static str { SCHEMA_ACTSPARSITY_REQUEST }
