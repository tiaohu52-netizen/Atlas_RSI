//! 贝叶斯后验收缩率（K 系列 K86 裁决接入）。
//!
//! K86 的裁决是 `schema`：对象是「给定显式样本量与先验/似然参数，贝叶斯后验收缩率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 后验收缩率 `n^{−α/(2α+1)}`（α 为光滑性，Ghosal–van der Vaart 型）是标准结果；**具体先验的超参数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_BAYES_REQUEST, SCHEMA_BAYES};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum BayesError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl BayesError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { BayesError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { BayesError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { BayesError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            BayesError::Missing(r) | BayesError::Undetermined(r) | BayesError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.bayes_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BayesRequest {
    /// 规模参数。
    pub n: u32,

    /// 样本量。
    pub samples: u32,

    /// 光滑性参数。
    pub alpha: f64,
}

/// 读数（产物 `atlas.bayes/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Bayes {
    /// 产物 schema 标识。
    pub schema: String,
    /// 后验收缩率。
    pub contraction_rate: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 收缩率 `n^{−α/(2α+1)}`：数学定义唯一来源是公式 `bayes_contraction`，生产路径经求值器取值。
pub fn contraction_rate(samples: u32, alpha: f64) -> Result<f64, BayesError> {
    if samples < 2 {
        return Err(BayesError::undetermined("samples_invalid: 样本量必须 ≥ 2"));
    }
    if !(alpha > 0.0) || !alpha.is_finite() {
        return Err(BayesError::undetermined("alpha_invalid: α 必须为正有限"));
    }
    eval_scalar(
        "bayes_contraction",
        &[
            atlas_formula::Value::Scalar(samples as f64),
            atlas_formula::Value::Scalar(alpha),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, BayesError> {
    atlas_compute::eval_scalar(name, args).map_err(BayesError::from)
}

impl From<atlas_compute::ExecFailure> for BayesError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        BayesError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &BayesRequest) -> Result<(), BayesError> {
    if request.n == 0 {
        return Err(BayesError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_bayes(request: &BayesRequest) -> Result<Bayes, BayesError> {
    validate(request)?;
    let reading = Bayes {
        schema: SCHEMA_BAYES.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "bayesian_posterior_contraction",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "contraction_rate": "bayes_contraction",
            },
            "note": "显式 n/α 上的收缩率；不执行推断",
        }),
        contraction_rate: contraction_rate(request.samples, request.alpha)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn bayes_request_schema() -> &'static str { SCHEMA_BAYES_REQUEST }
