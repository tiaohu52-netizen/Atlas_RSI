//! 程序综合（SyGuS / 构造即正确）（K 系列 K65 裁决接入）。
//!
//! K65 的裁决是 `schema`：对象是「给定显式规格与搜索空间，程序综合的搜索复杂度和构造即正确性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! SyGuS 的 CEGIS 迭代上界与搜索空间大小是标准结果；**具体综合器的性能未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SYNTH_REQUEST, SCHEMA_SYNTH};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SynthError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl SynthError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { SynthError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { SynthError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { SynthError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SynthError::Missing(r) | SynthError::Undetermined(r) | SynthError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.synth_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SynthRequest {
    /// 规模参数。
    pub n: u32,

    /// 程序比特数。
    pub bits: u32,
}

/// 读数（产物 `atlas.synth/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Synth {
    /// 产物 schema 标识。
    pub schema: String,
    /// 搜索空间大小。
    pub search_space: f64,

    /// 构造即正确性。
    pub constructively_correct: String,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 搜索空间大小 `2^bits`：数学定义唯一来源是公式 `synth_search_space`，生产路径经求值器取值。
///
/// 公式用 `exp(bits·log2)` 表达 `2^bits`（`pow` 要求指数是数字字面量，见 `sparseatt`）；
/// 口径只写在公式数据里，Rust 不再保留第二份手算。
pub fn search_space(bits: u32) -> Result<f64, SynthError> {
    eval_scalar("synth_search_space", &[atlas_formula::Value::Scalar(bits as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SynthError> {
    atlas_compute::eval_scalar(name, args).map_err(SynthError::from)
}

impl From<atlas_compute::ExecFailure> for SynthError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SynthError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &SynthRequest) -> Result<(), SynthError> {
    if request.n == 0 {
        return Err(SynthError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_synth(request: &SynthRequest) -> Result<Synth, SynthError> {
    validate(request)?;
    let reading = Synth {
        schema: SCHEMA_SYNTH.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "program_synthesis_space",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "search_space": "synth_search_space",
            },
            "note": "显式搜索空间规模上的综合界；不执行综合",
        }),
        search_space: search_space(request.bits)?,
        // 声明回显（常量字符串），不是标量闭式量：原样保留，属 T7 降级/补真计算范围。
        constructively_correct: "by_construction".into(),
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn synth_request_schema() -> &'static str { SCHEMA_SYNTH_REQUEST }
