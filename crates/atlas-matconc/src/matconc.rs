//! 矩阵浓度不等式（K 系列 K20 裁决接入）。
//!
//! K20 的裁决是 `边`：对象是「给定显式独立随机矩阵和，矩阵 Bernstein / Freedman 型尾界能否
//! 闭式给出，并与标量浓度（M19）区分其维数依赖」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的维数 `d`、方差代理 `σ²`、几乎必然界 `R` 与阈值 `t`。本模块不读
//! safetensors/GGUF payload，不加载任何模型，不构造随机矩阵；真实随机矩阵来自模型 ⇒
//! `needs_backend`。
//!
//! # 诚实边界
//!
//! 矩阵 Bernstein 界 `Pr[λ_max(ΣX_i) ≥ t] ≤ d·exp(−t²/(2σ²+2Rt/3))`（Tropp 定理 1.4 推论），
//! 矩阵 Hoeffding 界 `d·exp(−2t²/Σ(b_i−a_i)²)`。**维数依赖 `d` 是矩阵值特有的**，与标量
//! 集中（M19）不混 estimator。`t ≤ 0` ⇒ `undetermined(threshold_non_positive)`；
//! `σ² < 0` / `R < 0` / `Σ(b−a)² ≤ 0` ⇒ `undetermined`；`d = 0` ⇒ `undetermined`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MATCONC, SCHEMA_MATCONC_REQUEST};

/// 支持的界类型。
pub const KINDS: [&str; 2] = ["bernstein", "hoeffding"];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MatConcError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的随机矩阵实测。
    NeedsBackend(String),
}

impl MatConcError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MatConcError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MatConcError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MatConcError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MatConcError::Missing(reason)
            | MatConcError::Undetermined(reason)
            | MatConcError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.matconc_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatConcRequest {
    /// 界类型（见 [`KINDS`]）。
    pub kind: String,
    /// 矩阵维数 `d`。
    pub d: u32,
    /// 阈值 `t`。
    pub t: f64,
    /// 方差代理 `σ² = ‖Σ E[X_i²]‖`（Bernstein）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_sq: Option<f64>,
    /// 几乎必然界 `R ≥ ‖X_i‖`（Bernstein）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r: Option<f64>,
    /// `Σ(b_i−a_i)²`（Hoeffding）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_range_sq: Option<f64>,
}

/// 读数（产物 `atlas.matconc/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatConc {
    /// 产物 schema 标识。
    pub schema: String,
    /// 界类型。
    pub kind: String,
    /// 维数 `d`。
    pub d: u32,
    /// 阈值 `t`。
    pub t: f64,
    /// 尾界 `Pr[λ_max(ΣX_i) ≥ t]` 的上界。
    pub failure_probability: f64,
    /// 界是否空泛（`≥ 1` ⇒ 无信息）。
    pub vacuous: bool,
    /// 指数 `−t²/(2σ²+2Rt/3)` 或 `−2t²/Σ(b−a)²`。
    pub exponent: f64,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MatConcError> {
    atlas_compute::eval_scalar(name, args).map_err(MatConcError::from)
}

impl From<atlas_compute::ExecFailure> for MatConcError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MatConcError::Undetermined(failure.reason().to_string())
    }
}

/// 矩阵 Bernstein 尾界 `d·exp(−t²/(2σ²+2Rt/3))`：数学定义唯一来源是公式 `matconc_bernstein`，生产路径经求值器取值。
pub fn bernstein_failure(d: u32, t: f64, sigma_sq: f64, r: f64) -> Result<f64, MatConcError> {
    if d == 0 {
        return Err(MatConcError::undetermined("d_zero: 维数必须 ≥ 1"));
    }
    if !(t > 0.0) || !t.is_finite() {
        return Err(MatConcError::undetermined(format!(
            "threshold_non_positive: t = {t} 必须 > 0"
        )));
    }
    if !(sigma_sq >= 0.0) || !sigma_sq.is_finite() {
        return Err(MatConcError::undetermined(format!(
            "sigma_sq_invalid: σ² = {sigma_sq} 必须非负有限"
        )));
    }
    if !(r >= 0.0) || !r.is_finite() {
        return Err(MatConcError::undetermined(format!(
            "r_invalid: R = {r} 必须非负有限"
        )));
    }
    eval_scalar(
        "matconc_bernstein",
        &[
            atlas_formula::Value::Scalar(d as f64),
            atlas_formula::Value::Scalar(t),
            atlas_formula::Value::Scalar(sigma_sq),
            atlas_formula::Value::Scalar(r),
        ],
    )
}

/// 矩阵 Hoeffding 尾界 `d·exp(−2t²/Σ(b_i−a_i)²)`：数学定义唯一来源是公式 `matconc_hoeffding`，生产路径经求值器取值。
pub fn hoeffding_failure(d: u32, t: f64, sum_range_sq: f64) -> Result<f64, MatConcError> {
    if d == 0 {
        return Err(MatConcError::undetermined("d_zero: 维数必须 ≥ 1"));
    }
    if !(t > 0.0) || !t.is_finite() {
        return Err(MatConcError::undetermined(format!(
            "threshold_non_positive: t = {t} 必须 > 0"
        )));
    }
    if !(sum_range_sq > 0.0) || !sum_range_sq.is_finite() {
        return Err(MatConcError::undetermined(format!(
            "sum_range_sq_invalid: Σ(b−a)² = {sum_range_sq} 必须为正有限"
        )));
    }
    eval_scalar(
        "matconc_hoeffding",
        &[
            atlas_formula::Value::Scalar(d as f64),
            atlas_formula::Value::Scalar(t),
            atlas_formula::Value::Scalar(sum_range_sq),
        ],
    )
}

/// 由请求产出矩阵浓度读数。
pub fn evaluate_matconc(request: &MatConcRequest) -> Result<MatConc, MatConcError> {
    let kind = request.kind.as_str();
    if !KINDS.contains(&kind) {
        return Err(MatConcError::undetermined(format!(
            "unknown_kind: {:?} 未登记（支持 {:?}）",
            request.kind, KINDS
        )));
    }
    let (probability, exponent, probability_formula, exponent_formula) = match kind {
        "bernstein" => {
            let sigma_sq = request.sigma_sq.ok_or_else(|| {
                MatConcError::missing("sigma_sq: Bernstein 界需要方差代理 σ²")
            })?;
            let r = request
                .r
                .ok_or_else(|| MatConcError::missing("r: Bernstein 界需要几乎必然界 R"))?;
            let probability = bernstein_failure(request.d, request.t, sigma_sq, r)?;
            let exponent = eval_scalar(
                "matconc_bernstein_exponent",
                &[
                    atlas_formula::Value::Scalar(request.t),
                    atlas_formula::Value::Scalar(sigma_sq),
                    atlas_formula::Value::Scalar(r),
                ],
            )?;
            (
                probability,
                exponent,
                "matconc_bernstein",
                "matconc_bernstein_exponent",
            )
        }
        _ => {
            let sum_range_sq = request.sum_range_sq.ok_or_else(|| {
                MatConcError::missing("sum_range_sq: Hoeffding 界需要 Σ(b_i−a_i)²")
            })?;
            let probability = hoeffding_failure(request.d, request.t, sum_range_sq)?;
            let exponent = eval_scalar(
                "matconc_hoeffding_exponent",
                &[
                    atlas_formula::Value::Scalar(request.t),
                    atlas_formula::Value::Scalar(sum_range_sq),
                ],
            )?;
            (
                probability,
                exponent,
                "matconc_hoeffding",
                "matconc_hoeffding_exponent",
            )
        }
    };
    Ok(MatConc {
        schema: SCHEMA_MATCONC.into(),
        kind: request.kind.clone(),
        d: request.d,
        t: request.t,
        failure_probability: probability,
        vacuous: probability >= 1.0,
        exponent,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "matrix_concentration_tail",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "failure_probability": probability_formula,
                "exponent": exponent_formula,
            },
            "note": "显式 d/σ²/R 上的矩阵尾界；不构造随机矩阵、不读 payload；vacuous 是 ≥1 判定（Rust）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn matconc_request_schema() -> &'static str {
    SCHEMA_MATCONC_REQUEST
}

