//! 静态分析与抽象解释（K 系列 K52 裁决接入）。
//!
//! K52 的裁决是 `组件`：对象是「给定显式控制流图与抽象域，抽象解释的可达性过近似与不动点迭代能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 抽象解释的不动点迭代次数上界 `O(|状态|·|转移|)` 与 widening 的终止性是标准结果；**具体抽象域的最佳化未登记**。K52 是 87 个候选里唯一的 `组件` 裁决，按用户口径新增组件。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ANALYSIS_REQUEST, SCHEMA_ANALYSIS};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl AnalysisError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { AnalysisError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { AnalysisError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { AnalysisError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            AnalysisError::Missing(r) | AnalysisError::Undetermined(r) | AnalysisError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.analysis_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisRequest {
    /// 规模参数。
    pub n: u32,

    /// 抽象状态数。
    pub states: u32,

    /// 转移数。
    pub transitions: u32,
}

/// 读数（产物 `atlas.analysis/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Analysis {
    /// 产物 schema 标识。
    pub schema: String,
    /// 不动点迭代次数上界。
    pub fixpoint_iteration_bound: f64,

    /// 终止性判定。
    pub termination: String,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 不动点迭代次数上界 `|状态|·|转移|`：数学定义唯一来源是公式 `analysis_fixpoint_bound`，生产路径经求值器取值。
pub fn fixpoint_bound(states: u32, transitions: u32) -> Result<f64, AnalysisError> {
    eval_scalar(
        "analysis_fixpoint_bound",
        &[
            atlas_formula::Value::Scalar(states as f64),
            atlas_formula::Value::Scalar(transitions as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AnalysisError> {
    atlas_compute::eval_scalar(name, args).map_err(AnalysisError::from)
}

impl From<atlas_compute::ExecFailure> for AnalysisError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AnalysisError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &AnalysisRequest) -> Result<(), AnalysisError> {
    if request.n == 0 {
        return Err(AnalysisError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_analysis(request: &AnalysisRequest) -> Result<Analysis, AnalysisError> {
    validate(request)?;
    let bound = fixpoint_bound(request.states, request.transitions)?;
    let reading = Analysis {
        schema: SCHEMA_ANALYSIS.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "abstract_interpretation_fixpoint",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "fixpoint_iteration_bound": "analysis_fixpoint_bound",
            },
            "note": "显式 CFG 与抽象域规模上的不动点界；不执行静态分析",
        }),
        fixpoint_iteration_bound: bound,
        termination: "convergent_with_widening".into(),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn analysis_request_schema() -> &'static str { SCHEMA_ANALYSIS_REQUEST }
