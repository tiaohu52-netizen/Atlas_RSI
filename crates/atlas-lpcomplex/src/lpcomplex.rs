//! 线性规划的复杂度与条件数（K 系列 K16 裁决接入）。
//!
//! K16 的裁决是 `schema`：对象是「给定显式 LP `(c, A, b)`，单纯形法/内点法的最坏复杂度、
//! 平均复杂度与平滑分析结论能否闭式给出，并由对偶间隙与 Renegar 条件数判定解的数值可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的 LP 规模与已声明的对偶间隙/条件数。本模块不读 payload，不加载任何
//! 模型，不求解 LP。
//!
//! # 诚实边界
//!
//! Klee–Minty 最坏情形 `2^n`（指数）与内点法 `O(√n·L)`（多项式）是**已发表结论**；
//! 平滑分析（Spielman–Teng）是**概率结论**，本模块只登记其存在性、不构造扰动分布。
//! Renegar 条件数需要 LP 数据与其到 ill-posedness 的距离：**未登记为可算公式**，只接受
//! 调用方显式声明的值；`renegar_condition > 1/ε_machine` ⇒ `undetermined(ill_conditioned)`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_LPCOMPLEX, SCHEMA_LPCOMPLEX_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum LpComplexError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的 LP 数据。
    NeedsBackend(String),
}

impl LpComplexError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LpComplexError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LpComplexError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LpComplexError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            LpComplexError::Missing(reason)
            | LpComplexError::Undetermined(reason)
            | LpComplexError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.lpcomplex_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LpComplexRequest {
    /// 变量数 `n`。
    pub n: u32,
    /// 内点法的输入长度比特数 `L`（缺省 1）。
    #[serde(default)]
    pub l_bits: f64,
    /// 已声明的 Renegar 条件数（缺省不报条件数判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renegar_condition: Option<f64>,
    /// 机器单位舍入（缺省 f64）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_roundoff: Option<f64>,
    /// 原始目标值 `c^T x`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primal_objective: Option<f64>,
    /// 对偶目标值 `b^T y`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_objective: Option<f64>,
}

/// 读数（产物 `atlas.lpcomplex/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LpComplex {
    /// 产物 schema 标识。
    pub schema: String,
    /// 变量数。
    pub n: u32,
    /// Klee–Minty 最坏情形迭代数 `2^n`。
    pub klee_minty_worst_case: f64,
    /// 内点法复杂度 `√n·L`。
    pub interior_point_complexity: f64,
    /// 对偶间隙 `c^T x − b^T y`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duality_gap: Option<f64>,
    /// Renegar 条件数（调用方声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub renegar_condition: Option<f64>,
    /// 是否病态（`cond > 1/u`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ill_conditioned: Option<bool>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LpComplexError> {
    atlas_compute::eval_scalar(name, args).map_err(LpComplexError::from)
}

impl From<atlas_compute::ExecFailure> for LpComplexError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LpComplexError::Undetermined(failure.reason().to_string())
    }
}

/// Klee–Minty 最坏情形迭代数 `2^n`：数学定义唯一来源是公式 `lp_klee_minty`，生产路径经求值器取值。
pub fn klee_minty_worst_case(n: u32) -> Result<f64, LpComplexError> {
    eval_scalar("lp_klee_minty", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 内点法复杂度 `√n·L`（Karmarkar 型多项式界）：数学定义唯一来源是公式 `lp_interior_point`，生产路径经求值器取值。
pub fn interior_point_complexity(n: u32, l_bits: f64) -> Result<f64, LpComplexError> {
    if !(l_bits >= 0.0) || !l_bits.is_finite() {
        return Err(LpComplexError::undetermined(format!(
            "l_bits_invalid: L = {l_bits} 必须非负有限"
        )));
    }
    eval_scalar(
        "lp_interior_point",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(l_bits),
        ],
    )
}

/// 对偶间隙 `c^T x − b^T y`：数学定义唯一来源是公式 `lp_duality_gap`，生产路径经求值器取值。
pub fn duality_gap(primal_objective: f64, dual_objective: f64) -> Result<f64, LpComplexError> {
    eval_scalar(
        "lp_duality_gap",
        &[
            atlas_formula::Value::Scalar(primal_objective),
            atlas_formula::Value::Scalar(dual_objective),
        ],
    )
}

/// 由请求产出 LP 复杂度读数。
pub fn evaluate_lpcomplex(request: &LpComplexRequest) -> Result<LpComplex, LpComplexError> {
    if request.n == 0 {
        return Err(LpComplexError::undetermined("n_zero: 变量数必须 ≥ 1"));
    }
    if !(request.l_bits >= 0.0) || !request.l_bits.is_finite() {
        return Err(LpComplexError::undetermined(format!(
            "l_bits_invalid: L = {} 必须非负有限",
            request.l_bits
        )));
    }
    let gap = match (request.primal_objective, request.dual_objective) {
        (Some(p), Some(d)) => Some(duality_gap(p, d)?),
        _ => None,
    };
    let unit = request.unit_roundoff.unwrap_or(2.0f64.powi(-53));
    if let Some(u) = request.unit_roundoff {
        if !(u > 0.0) || !u.is_finite() {
            return Err(LpComplexError::undetermined(format!(
                "unit_roundoff_invalid: u = {u} 必须为正有限"
            )));
        }
    }
    let mut ill_conditioned = None;
    let mut status = "ready".to_string();
    let mut reason = None;
    if let Some(cond) = request.renegar_condition {
        if !(cond >= 0.0) || !cond.is_finite() {
            return Err(LpComplexError::undetermined(format!(
                "renegar_invalid: 条件数必须非负有限，收到 {cond}"
            )));
        }
        let ill = cond > 1.0 / unit;
        ill_conditioned = Some(ill);
        if ill {
            status = "undetermined".into();
            reason = Some(format!(
                "ill_conditioned: Renegar 条件数 {cond} > 1/u = {}",
                1.0 / unit
            ));
        }
    }
    Ok(LpComplex {
        schema: SCHEMA_LPCOMPLEX.into(),
        n: request.n,
        klee_minty_worst_case: klee_minty_worst_case(request.n)?,
        interior_point_complexity: interior_point_complexity(request.n, request.l_bits)?,
        duality_gap: gap,
        renegar_condition: request.renegar_condition,
        ill_conditioned,
        status,
        reason,
        provenance: json!({
            "estimator": "linear_programming_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "klee_minty_worst_case": "lp_klee_minty",
                "interior_point_complexity": "lp_interior_point",
                "duality_gap": "lp_duality_gap",
            },
            "note": "显式规模/声明条件数上的 LP 复杂度数据；不求解 LP；Renegar 病态判定是 cond>1/u 谓词（Rust）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn lpcomplex_request_schema() -> &'static str {
    SCHEMA_LPCOMPLEX_REQUEST
}
