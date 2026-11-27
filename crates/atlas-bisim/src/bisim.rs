//! 程序语义等价与互模拟（K 系列 K58 裁决接入）。
//!
//! K58 的裁决是 `schema`：对象是「给定显式迁移系统与标签集，互模拟等价与迹等价的判据能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 互模拟等价的划分精化复杂度 `O(m·log n)` 与迹等价 ⊇ 互模拟是标准结果；**无限状态系统的互模拟判定不可判定** ⇒ 只接受有限声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_BISIM_REQUEST, SCHEMA_BISIM};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum BisimError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl BisimError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { BisimError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { BisimError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { BisimError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            BisimError::Missing(r) | BisimError::Undetermined(r) | BisimError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.bisim_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BisimRequest {
    /// 规模参数。
    pub n: u32,

    /// 状态数。
    pub states: u32,

    /// 迁移数。
    pub transitions: u32,
}

/// 读数（产物 `atlas.bisim/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Bisim {
    /// 产物 schema 标识。
    pub schema: String,
    /// 划分精化复杂度（leading 阶）。
    pub refinement_complexity: f64,

    /// 迹等价判定。
    pub trace_equivalent: String,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 划分精化复杂度 `m·log n`：数学定义唯一来源是公式 `bisim_refinement`，生产路径经求值器取值。
///
/// 定义域由求值器守住：`log` 的操作数必须为正，`states = 0` 如实报 undetermined，不取绝对值也不平移。
pub fn refinement_complexity(states: u32, transitions: u32) -> Result<f64, BisimError> {
    eval_scalar(
        "bisim_refinement",
        &[
            atlas_formula::Value::Scalar(transitions as f64),
            atlas_formula::Value::Scalar(states as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, BisimError> {
    atlas_compute::eval_scalar(name, args).map_err(BisimError::from)
}

impl From<atlas_compute::ExecFailure> for BisimError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        BisimError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &BisimRequest) -> Result<(), BisimError> {
    if request.n == 0 {
        return Err(BisimError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_bisim(request: &BisimRequest) -> Result<Bisim, BisimError> {
    validate(request)?;
    let complexity = refinement_complexity(request.states, request.transitions)?;
    let reading = Bisim {
        schema: SCHEMA_BISIM.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "bisimulation_and_trace_equivalence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "refinement_complexity": "bisim_refinement",
            },
            "note": "显式状态/迁移数上的互模拟复杂度；不执行精化",
        }),
        refinement_complexity: complexity,
        trace_equivalent: "needs_partition_refinement".into(),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn bisim_request_schema() -> &'static str { SCHEMA_BISIM_REQUEST }
