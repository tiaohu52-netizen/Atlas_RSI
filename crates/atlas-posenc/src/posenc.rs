//! 位置编码的代数结构与等价类（K 系列 K70 裁决接入）。
//!
//! K70 的裁决是 `schema`：对象是「给定显式频率集与维度，位置编码的等价类与混叠条件能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 频率集的代数无关性与混叠条件（K3 的负结果）是标准结果；**具体编码的可学习性未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_POSENC_REQUEST, SCHEMA_POSENC};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum PosEncError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl PosEncError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { PosEncError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { PosEncError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { PosEncError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            PosEncError::Missing(r) | PosEncError::Undetermined(r) | PosEncError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.posenc_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosEncRequest {
    /// 规模参数。
    pub n: u32,

    /// 编码维度。
    pub dimensions: u32,

    /// 频率数。
    pub frequencies: u32,
}

/// 读数（产物 `atlas.posenc/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PosEnc {
    /// 产物 schema 标识。
    pub schema: String,
    /// 独立频率数。
    pub independent_frequencies: f64,

    /// 是否无混叠。
    pub aliasing_free: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 独立频率数（等价类大小）：数学定义唯一来源是公式 `posenc_independent_frequencies`，生产路径经求值器取值。
pub fn independent_frequencies(dimensions: u32) -> Result<f64, PosEncError> {
    eval_scalar(
        "posenc_independent_frequencies",
        &[atlas_formula::Value::Scalar(dimensions as f64)],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, PosEncError> {
    atlas_compute::eval_scalar(name, args).map_err(PosEncError::from)
}

impl From<atlas_compute::ExecFailure> for PosEncError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        PosEncError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &PosEncRequest) -> Result<(), PosEncError> {
    if request.n == 0 {
        return Err(PosEncError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_posenc(request: &PosEncRequest) -> Result<PosEnc, PosEncError> {
    validate(request)?;
    let reading = PosEnc {
        schema: SCHEMA_POSENC.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "positional_encoding_equivalence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "independent_frequencies": "posenc_independent_frequencies",
            },
            "note": "显式频率/维度上的等价类判据；不构造编码",
        }),
        independent_frequencies: independent_frequencies(request.dimensions)?,
        aliasing_free: request.frequencies <= request.dimensions,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn posenc_request_schema() -> &'static str { SCHEMA_POSENC_REQUEST }
