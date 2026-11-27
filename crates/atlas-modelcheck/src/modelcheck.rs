//! 模型检验与时序逻辑（K 系列 K55 裁决接入）。
//!
//! K55 的裁决是 `schema`：对象是「给定显式 Kripke 结构与 LTL/CTL 公式长度，模型检验的复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! LTL 模型检验的 `PSPACE` 与 CTL 的 `P` 复杂度、状态爆炸 `O(|S|·|φ|)` 是标准结果；**SAT 编码的具体系数未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MODELCHECK_REQUEST, SCHEMA_MODELCHECK};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ModelCheckError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ModelCheckError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ModelCheckError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ModelCheckError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ModelCheckError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ModelCheckError::Missing(r) | ModelCheckError::Undetermined(r) | ModelCheckError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.modelcheck_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelCheckRequest {
    /// 规模参数。
    pub n: u32,

    /// 状态数。
    pub states: u32,

    /// 公式长度。
    pub formula_len: u32,
}

/// 读数（产物 `atlas.modelcheck/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelCheck {
    /// 产物 schema 标识。
    pub schema: String,
    /// CTL 模型检验复杂度（leading 阶）。
    pub ctl_complexity: f64,

    /// 状态爆炸上界。
    pub state_exploration_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// CTL 模型检验复杂度 `|S|·|φ|`：数学定义唯一来源是公式 `modelcheck_ctl`，生产路径经求值器取值。
pub fn ctl_complexity(states: u32, formula_len: u32) -> Result<f64, ModelCheckError> {
    eval_scalar(
        "modelcheck_ctl",
        &[
            atlas_formula::Value::Scalar(states as f64),
            atlas_formula::Value::Scalar(formula_len as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ModelCheckError> {
    atlas_compute::eval_scalar(name, args).map_err(ModelCheckError::from)
}

impl From<atlas_compute::ExecFailure> for ModelCheckError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ModelCheckError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &ModelCheckRequest) -> Result<(), ModelCheckError> {
    if request.n == 0 {
        return Err(ModelCheckError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_modelcheck(request: &ModelCheckRequest) -> Result<ModelCheck, ModelCheckError> {
    validate(request)?;
    let ctl = ctl_complexity(request.states, request.formula_len)?;
    let reading = ModelCheck {
        schema: SCHEMA_MODELCHECK.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "temporal_model_checking",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "ctl_complexity": "modelcheck_ctl",
                "state_exploration_bound": "modelcheck_ctl",
            },
            "note": "显式状态数/公式长度上的模型检验复杂度；不执行模型检验",
        }),
        ctl_complexity: ctl,
        // 状态爆炸上界与 CTL 复杂度是同一条闭式（同值别名），不是第二次计算。
        state_exploration_bound: ctl,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn modelcheck_request_schema() -> &'static str { SCHEMA_MODELCHECK_REQUEST }
