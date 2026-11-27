//! 差分测试的统计功效与样本量（K 系列 K66 裁决接入）。
//!
//! K66 的裁决是 `边`：对象是「给定显式实现数与差异概率，差分测试所需样本量与统计功效能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 差分测试的样本量 `O(log(1/δ)/p)`（p 为单次差异概率）与功效 `1−β` 是标准结果；**差异的相关性未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_DIFFTEST_REQUEST, SCHEMA_DIFFTEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum DiffTestError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl From<atlas_compute::ExecFailure> for DiffTestError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        DiffTestError::Undetermined(failure.reason().to_string())
    }
}

impl DiffTestError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { DiffTestError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { DiffTestError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { DiffTestError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            DiffTestError::Missing(r) | DiffTestError::Undetermined(r) | DiffTestError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.difftest_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiffTestRequest {
    /// 规模参数。
    pub n: u32,

    /// 失败概率。
    pub delta: f64,

    /// 单次差异概率。
    pub p: f64,
}

/// 读数（产物 `atlas.difftest/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiffTest {
    /// 产物 schema 标识。
    pub schema: String,
    /// 所需样本量（leading 阶）。
    pub sample_size: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 样本量 `log(1/δ)/p`：数学定义唯一来源是公式 `difftest_samples`，生产路径经求值器取值。
pub fn sample_size(delta: f64, p: f64) -> Result<f64, DiffTestError> {
    if !(delta > 0.0) || !(delta < 1.0) || !delta.is_finite() {
        return Err(DiffTestError::undetermined("delta_invalid: δ 必须在 (0,1)"));
    }
    if !(p > 0.0) || !p.is_finite() {
        return Err(DiffTestError::undetermined("p_invalid: p 必须为正有限"));
    }
    eval_scalar(
        "difftest_samples",
        &[
            atlas_formula::Value::Scalar(delta),
            atlas_formula::Value::Scalar(p),
        ],
    )
}

/// 公式求值器是闭式算术的唯一实现：失败如实报 undetermined，不回退手写算式（无影子算式）。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, DiffTestError> {
    atlas_compute::eval_scalar(name, args).map_err(DiffTestError::from)
}
fn validate(request: &DiffTestRequest) -> Result<(), DiffTestError> {
    if request.n == 0 {
        return Err(DiffTestError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_difftest(request: &DiffTestRequest) -> Result<DiffTest, DiffTestError> {
    validate(request)?;
    let reading = DiffTest {
        schema: SCHEMA_DIFFTEST.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "differential_testing_power",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "sample_size": "difftest_samples",
            },
            "note": "显式 p/δ 上的样本量；不执行差分测试",
        }),
        sample_size: sample_size(request.delta, request.p)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn difftest_request_schema() -> &'static str { SCHEMA_DIFFTEST_REQUEST }
