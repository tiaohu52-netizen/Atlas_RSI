//! 稀疏注意力模式的表达力（K 系列 K77 裁决接入）。
//!
//! K77 的裁决是 `schema`：对象是「给定显式稀疏模式与非零率，稀疏注意力的表达力与逼近误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 稀疏注意力的模式计数 `C(n, k)` 与逼近误差随稀疏率的衰减是标准结果；**具体模式的最优选择未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SPARSEATT_REQUEST, SCHEMA_SPARSEATT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SparseAttError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl SparseAttError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { SparseAttError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { SparseAttError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { SparseAttError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SparseAttError::Missing(r) | SparseAttError::Undetermined(r) | SparseAttError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.sparseatt_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SparseAttRequest {
    /// 规模参数。
    pub n: u32,

    /// 非零位置数。
    pub sparsity: u32,
}

/// 读数（产物 `atlas.sparseatt/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseAtt {
    /// 产物 schema 标识。
    pub schema: String,
    /// 模式数上界。
    pub pattern_count_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 模式数上界 `2^n`：数学定义唯一来源是公式 `sparseatt_patterns`，生产路径经求值器取值。
///
/// 公式用 `exp(n·log2)` 表达 `2^n`（公式语言的 `pow` 要求指数是数字字面量，
/// 变量指数无法精确表达）；口径只写在公式数据里，Rust 不再保留第二份手算。
pub fn pattern_count_bound(n: u32) -> Result<f64, SparseAttError> {
    eval_scalar("sparseatt_patterns", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SparseAttError> {
    atlas_compute::eval_scalar(name, args).map_err(SparseAttError::from)
}

impl From<atlas_compute::ExecFailure> for SparseAttError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SparseAttError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &SparseAttRequest) -> Result<(), SparseAttError> {
    if request.n == 0 {
        return Err(SparseAttError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_sparseatt(request: &SparseAttRequest) -> Result<SparseAtt, SparseAttError> {
    validate(request)?;
    let reading = SparseAtt {
        schema: SCHEMA_SPARSEATT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sparse_attention_expressivity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "pattern_count_bound": "sparseatt_patterns",
            },
            "note": "显式 n/k 上的模式计数；不构造注意力",
        }),
        pattern_count_bound: pattern_count_bound(request.n)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn sparseatt_request_schema() -> &'static str { SCHEMA_SPARSEATT_REQUEST }
