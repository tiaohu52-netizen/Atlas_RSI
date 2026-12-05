//! IR 设计与静态单赋值形式（SSA/支配/数据流）（K 系列 K60 裁决接入）。
//!
//! K60 的裁决是 `schema`：对象是「给定显式控制流图，SSA 构造的 φ 函数数、支配边界与数据流方程能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! SSA 构造的 φ 函数数上界 `O(边数)` 与支配边界计算复杂度是标准结果；**具体寄存器压力未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SSA_REQUEST, SCHEMA_SSA};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SsaError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl SsaError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { SsaError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { SsaError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { SsaError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SsaError::Missing(r) | SsaError::Undetermined(r) | SsaError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.ssa_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SsaRequest {
    /// 规模参数。
    pub n: u32,

    /// CFG 边数。
    pub edges: u32,

    /// 基本块数。
    pub blocks: u32,
}

/// 读数（产物 `atlas.ssa/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Ssa {
    /// 产物 schema 标识。
    pub schema: String,
    /// φ 函数数上界。
    pub phi_bound: f64,

    /// 支配边界计算复杂度（leading 阶）。
    pub dominance_complexity: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// φ 函数数上界。
///
/// **恒等回显**：`O(边数)` 的 leading 阶就是把声明的边数原样读出，没有独立算术可迁
/// ——库内对应登记行本身就是恒等，经求值只会把同一个数再取一遍，故本 crate 显式声明
/// 不迁（provenance 的 `declared_not_formula`），不从公式库取值。
pub fn phi_bound(edges: u32) -> f64 { edges as f64 }

/// 支配边界复杂度（leading 阶 `块数·边数`）：数学定义唯一来源是公式
/// `ssa_dominance_complexity`，生产路径经求值器取值。
pub fn dominance_complexity(blocks: u32, edges: u32) -> Result<f64, SsaError> {
    eval_scalar(
        "ssa_dominance_complexity",
        &[
            atlas_formula::Value::Scalar(blocks as f64),
            atlas_formula::Value::Scalar(edges as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SsaError> {
    atlas_compute::eval_scalar(name, args).map_err(SsaError::from)
}

impl From<atlas_compute::ExecFailure> for SsaError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SsaError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &SsaRequest) -> Result<(), SsaError> {
    if request.n == 0 {
        return Err(SsaError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_ssa(request: &SsaRequest) -> Result<Ssa, SsaError> {
    validate(request)?;
    let reading = Ssa {
        schema: SCHEMA_SSA.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "ssa_and_dominance",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "dominance_complexity": "ssa_dominance_complexity",
            },
            "declared_not_formula": {
                "phi_bound": {
                    "kind": "independent_reference",
                    "subkind": "identity_echo",
                    "reason": "CFG 边数原样回显；库内登记行是恒等 edges，无独立算术可迁，不经公式求值",
                },
            },
            "note": "显式 CFG 规模上的 SSA 构造界；不执行 SSA 构造。phi_bound 的恒等回显声明见 declared_not_formula",
        }),
        phi_bound: phi_bound(request.edges),
        dominance_complexity: dominance_complexity(request.blocks, request.edges)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn ssa_request_schema() -> &'static str { SCHEMA_SSA_REQUEST }
