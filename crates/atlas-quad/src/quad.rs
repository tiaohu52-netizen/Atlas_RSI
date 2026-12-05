//! 数值积分与高斯求积的误差理论（K 系列 K26 裁决接入）。
//!
//! K26 的裁决是 `边`：对象是「给定显式被积函数与区间，Gauss-Legendre / Clenshaw-Curtis 求积的
//! 误差能否由 Peano 核/解析延拓闭式界定，并判定何时谱精度成立」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的求积点数、Bernstein 椭圆参数与精度常数。本模块不读 payload，不加载任何
//! 模型，不执行求积。
//!
//! # 诚实边界
//!
//! Gauss 求积对 `2n−1` 次多项式精确、解析函数的误差 `≤ C·ρ^{−2n}`（ρ 为 Bernstein 椭圆参数）
//! 是标准结果；**Peano 核余项与 Euler–Maclaurin 公式的具体系数未登记**（依赖被积函数导数）。
//! `ρ ≤ 1` ⇒ `undetermined(rho_not_analytic)`（谱精度前提不成立）；`n < 1` ⇒ `undetermined`。
//! 与 **K0**（算术误差）、**K27**（QMC）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_QUAD, SCHEMA_QUAD_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum QuadError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3 的函数值。
    NeedsBackend(String),
}

impl QuadError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        QuadError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        QuadError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        QuadError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            QuadError::Missing(reason)
            | QuadError::Undetermined(reason)
            | QuadError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.quad_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QuadRequest {
    /// 求积节点数 `n`。
    pub n: u32,
    /// Bernstein 椭圆参数 `ρ`（解析函数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho: Option<f64>,
    /// 误差常数 `C`（缺省 1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant: Option<f64>,
}

/// 读数（产物 `atlas.quad/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Quad {
    /// 产物 schema 标识。
    pub schema: String,
    /// 求积节点数。
    pub n: u32,
    /// Gauss 求积精确度（`2n−1` 次多项式）。
    pub exactness_degree: u32,
    /// 谱精度误差界 `C·ρ^{−2n}`（若给 `ρ`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_error_bound: Option<f64>,
    /// 谱精度是否成立（`ρ > 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_accuracy: Option<bool>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, QuadError> {
    atlas_compute::eval_scalar(name, args).map_err(QuadError::from)
}

impl From<atlas_compute::ExecFailure> for QuadError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        QuadError::Undetermined(failure.reason().to_string())
    }
}

/// Gauss 求积精确度 `2n−1`（`n = 0` 时无定义，取 0 而不是下溢）。
///
/// 这是 **u32 整数饱和记账**，不是浮点闭式：产物字段 `exactness_degree` 是 `u32`，
/// 且 `n = 0` 时仍要产出带 `undetermined` 状态的读数（见 `evaluate_quad`）。
/// 库内对应登记行是 scalar 版 `2n−1`：无法表达整数饱和语义与 `n = 0` 的既有约定，
/// 且 `n` 取到 u32 上界时 scalar 结果本身就超出 `u32` ⇒ 如实留在 Rust，不强行改成
/// `Result` 而破坏读数形状；不迁声明见 provenance 的 `declared_not_formula`。
pub fn gauss_exactness_degree(n: u32) -> u32 {
    n.saturating_mul(2).saturating_sub(1)
}

/// 谱精度误差界 `C·ρ^{−2n}`：数学定义唯一来源是公式 `quad_spectral_error_bound`。
pub fn spectral_error_bound(n: u32, rho: f64, constant: f64) -> Result<f64, QuadError> {
    if n < 1 {
        return Err(QuadError::undetermined("n_invalid: 节点数必须 ≥ 1"));
    }
    if !(rho > 1.0) || !rho.is_finite() {
        return Err(QuadError::undetermined(format!(
            "rho_not_analytic: ρ = {rho} 必须 > 1（谱精度前提）"
        )));
    }
    if !(constant >= 0.0) || !constant.is_finite() {
        return Err(QuadError::undetermined(format!(
            "constant_invalid: C = {constant} 必须非负有限"
        )));
    }
    eval_scalar(
        "quad_spectral_error_bound",
        &[
            atlas_formula::Value::Scalar(constant),
            atlas_formula::Value::Scalar(rho),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// 由请求产出求积误差读数。
pub fn evaluate_quad(request: &QuadRequest) -> Result<Quad, QuadError> {
    let mut status = "ready".to_string();
    let mut reason = None;
    let mut bound = None;
    let mut spectral = None;
    if request.n < 1 {
        // 规模缺失：保留读数，由内在 status 如实标 undetermined（不把整条边变成顶层 Undetermined）。
        status = "undetermined".into();
        reason = Some("n_invalid: 节点数必须 ≥ 1".into());
    } else if let Some(rho) = request.rho {
        let c = request.constant.unwrap_or(1.0);
        match spectral_error_bound(request.n, rho, c) {
            Ok(value) => {
                bound = Some(value);
                spectral = Some(true);
            }
            Err(error) => {
                if rho <= 1.0 {
                    // 谱精度前提不成立：保留读数，由内在 status 如实标 undetermined
                    // （不用 `?` 把整条边变成顶层 Undetermined）。
                    spectral = Some(false);
                    status = "undetermined".into();
                    reason = Some(format!(
                        "rho_not_analytic: ρ = {rho} ≤ 1 ⇒ 谱精度前提不成立（已按公式给出界，但不成立）"
                    ));
                } else {
                    return Err(error);
                }
            }
        }
    }
    Ok(Quad {
        schema: SCHEMA_QUAD.into(),
        n: request.n,
        exactness_degree: gauss_exactness_degree(request.n),
        spectral_error_bound: bound,
        spectral_accuracy: spectral,
        status,
        reason,
        provenance: json!({
            "estimator": "quadrature_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "spectral_error_bound": "quad_spectral_error_bound",
            },
            "declared_not_formula": {
                "exactness_degree": {
                    "kind": "independent_reference",
                    "subkind": "integer_saturation",
                    "reason": "u32 饱和整数记账：n=0 取 0、上溢取 u32::MAX；库内登记行是 scalar 2n−1，口径不同，不经公式求值",
                },
            },
            "note": "显式 n/ρ/C 上的求积误差界；不执行求积。exactness_degree 是 u32 整数饱和记账\
                     （n=0 仍产出读数），spectral_accuracy 是判据，均不是浮点闭式公式量（exactness_degree 的不迁声明见 declared_not_formula）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn quad_request_schema() -> &'static str {
    SCHEMA_QUAD_REQUEST
}
