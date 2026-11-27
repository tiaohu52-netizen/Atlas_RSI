//! 可复现性与构建系统（K 系列 K63 裁决接入）。
//!
//! K63 的裁决是 `schema`：对象是「给定显式依赖图与构建步数，构建的可复现性与增量重建的正确性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 确定性构建的依赖闭包与增量重建的正确性条件是标准结果；**分布式构建的缓存一致性未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_REPRO_REQUEST, SCHEMA_REPRO};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ReproError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ReproError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ReproError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ReproError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ReproError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ReproError::Missing(r) | ReproError::Undetermined(r) | ReproError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.repro_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。`deterministic` 是被测对象的声明事实，保留。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReproRequest {
    /// 规模参数。
    pub n: u32,

    /// 构建步数。
    pub steps: u32,

    /// 是否确定性构建。
    pub deterministic: bool,
}

/// 读数（产物 `atlas.repro/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Repro {
    /// 产物 schema 标识。
    pub schema: String,
    /// 依赖闭包大小上界。
    pub dependency_closure: f64,

    /// 是否可复现。
    pub reproducible: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 依赖闭包大小上界：数学定义唯一来源是公式 `repro_dependency_closure`，生产路径经求值器取值。
pub fn dependency_closure(steps: u32) -> Result<f64, ReproError> {
    eval_scalar(
        "repro_dependency_closure",
        &[atlas_formula::Value::Scalar(steps as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ReproError> {
    atlas_compute::eval_scalar(name, args).map_err(ReproError::from)
}

impl From<atlas_compute::ExecFailure> for ReproError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ReproError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &ReproRequest) -> Result<(), ReproError> {
    if request.n == 0 {
        return Err(ReproError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_repro(request: &ReproRequest) -> Result<Repro, ReproError> {
    validate(request)?;
    let reading = Repro {
        schema: SCHEMA_REPRO.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "build_reproducibility",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "dependency_closure": "repro_dependency_closure",
            },
            "note": "显式依赖图规模上的可复现性判据；不执行构建",
        }),
        dependency_closure: dependency_closure(request.steps)?,
        reproducible: request.deterministic,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn repro_request_schema() -> &'static str { SCHEMA_REPRO_REQUEST }
