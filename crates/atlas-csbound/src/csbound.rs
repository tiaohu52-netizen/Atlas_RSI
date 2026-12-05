//! 压缩感知的恢复界（ML 理论轴）（K 系列 K92 裁决接入）。
//!
//! K92 的裁决是 `schema`：对象是「给定显式稀疏度与测量数，压缩感知的恢复界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 互相干型恢复条件 `k < (1+1/μ)/2` 与 RIP 型 `δ_2k < √2−1` 是标准结果；与 **K32** 相邻但落点不同（ML 理论 vs 科学计算）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_CSBOUND_REQUEST, SCHEMA_CSBOUND};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CsBoundError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl CsBoundError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { CsBoundError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { CsBoundError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { CsBoundError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CsBoundError::Missing(r) | CsBoundError::Undetermined(r) | CsBoundError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.csbound_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CsBoundRequest {
    /// 规模参数。
    pub n: u32,

    /// 稀疏度。
    pub k: u32,

    /// 互相干。
    pub mu: f64,
}

/// 读数（产物 `atlas.csbound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CsBound {
    /// 产物 schema 标识。
    pub schema: String,
    /// 互相干恢复界。
    pub coherence_bound: f64,

    /// 是否满足互相干条件。
    pub recoverable: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 互相干恢复界 `(1+1/μ)/2`：数学定义唯一来源是公式 `csrec_l0_uniqueness_bound`（`csbound_coherence` 是到它的显式引用），生产路径经求值器取值。
pub fn coherence_bound(mu: f64) -> Result<f64, CsBoundError> {
    if !(mu > 0.0) || !mu.is_finite() {
        return Err(CsBoundError::undetermined("mu_invalid: μ 必须为正有限"));
    }
    eval_scalar("csbound_coherence", &[atlas_formula::Value::Scalar(mu)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CsBoundError> {
    atlas_compute::eval_scalar(name, args).map_err(CsBoundError::from)
}

impl From<atlas_compute::ExecFailure> for CsBoundError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CsBoundError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &CsBoundRequest) -> Result<(), CsBoundError> {
    if request.n == 0 {
        return Err(CsBoundError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_csbound(request: &CsBoundRequest) -> Result<CsBound, CsBoundError> {
    validate(request)?;
    let bound = coherence_bound(request.mu)?;
    let reading = CsBound {
        schema: SCHEMA_CSBOUND.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "compressed_sensing_recovery_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "coherence_bound": "csbound_coherence",
            },
            "note": "显式 k/μ/δ 上的恢复界；不执行恢复",
        }),
        coherence_bound: bound,
        recoverable: (request.k as f64) < bound,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn csbound_request_schema() -> &'static str { SCHEMA_CSBOUND_REQUEST }
