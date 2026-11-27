//! 符号执行与路径约束（K 系列 K59 裁决接入）。
//!
//! K59 的裁决是 `边`：对象是「给定显式分支数与路径约束长度，符号执行的路径爆炸与约束求解代价能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 路径数上界 `2^分支数` 与约束求解的 NP-hard 性是标准结果；**具体求解器的性能依赖编码** ⇒ 未登记。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SYMEXEC_REQUEST, SCHEMA_SYMEXEC};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SymExecError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl SymExecError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { SymExecError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { SymExecError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { SymExecError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SymExecError::Missing(r) | SymExecError::Undetermined(r) | SymExecError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.symexec_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SymExecRequest {
    /// 规模参数。
    pub n: u32,

    /// 分支数。
    pub branches: u32,
}

/// 读数（产物 `atlas.symexec/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SymExec {
    /// 产物 schema 标识。
    pub schema: String,
    /// 路径数上界。
    pub path_count_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 路径数上界 `2^分支数`：数学定义唯一来源是公式 `symexec_paths`，生产路径经求值器取值。
///
/// 公式用 `exp(分支数·log2)` 表达 `2^分支数`（`pow` 要求指数是数字字面量，见 `sparseatt`）；
/// 口径只写在公式数据里，Rust 不再保留第二份手算。
pub fn path_count_bound(branches: u32) -> Result<f64, SymExecError> {
    eval_scalar(
        "symexec_paths",
        &[atlas_formula::Value::Scalar(branches as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SymExecError> {
    atlas_compute::eval_scalar(name, args).map_err(SymExecError::from)
}

impl From<atlas_compute::ExecFailure> for SymExecError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SymExecError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &SymExecRequest) -> Result<(), SymExecError> {
    if request.n == 0 {
        return Err(SymExecError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_symexec(request: &SymExecRequest) -> Result<SymExec, SymExecError> {
    validate(request)?;
    let reading = SymExec {
        schema: SCHEMA_SYMEXEC.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "symbolic_execution_paths",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "path_count_bound": "symexec_paths",
            },
            "note": "显式分支数上的路径爆炸界；不执行符号执行",
        }),
        path_count_bound: path_count_bound(request.branches)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn symexec_request_schema() -> &'static str { SCHEMA_SYMEXEC_REQUEST }
