//! 拟蒙特卡洛与差异度理论（K 系列 K27 裁决接入）。
//!
//! K27 的裁决是 `边`：对象是「给定显式被积函数与点集，Koksma–Hlawka 不等式、星偏差与 QMC 误差
//! 能否闭式界定，并与 MC 的 `O(1/√n)` 比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的 Hardy–Krause 变差、星偏差与点集规模。本模块不读 payload，不加载任何
//! 模型，不生成点集。
//!
//! # 诚实边界
//!
//! Koksma–Hlawka `|I−Q| ≤ V(f)·D*_n`、Sobol/Halton 的 `(log n)^d/n` 型界与 MC 的 `1/√n`
//! 是标准结果；**星偏差的 Roth 下界常数未登记**（依赖维数与对数幂）。`V(f) < 0` 或 `D* < 0`
//! ⇒ `undetermined`；`n < 2` ⇒ `undetermined`。与 **M19**（概率集中）、**K26**（确定性求积）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_QMC, SCHEMA_QMC_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum QmcError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3 的函数值。
    NeedsBackend(String),
}

impl QmcError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        QmcError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        QmcError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        QmcError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            QmcError::Missing(reason)
            | QmcError::Undetermined(reason)
            | QmcError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.qmc_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QmcRequest {
    /// 点数 `n`。
    pub n: u32,
    /// 维数 `d`。
    pub d: u32,
    /// Hardy–Krause 变差 `V(f)`（缺省不报 KH 界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation: Option<f64>,
    /// 星偏差 `D*_n`（缺省用 Sobol/Halton 型 `(log n)^d/n` 估计）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub star_discrepancy: Option<f64>,
}

/// 读数（产物 `atlas.qmc/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Qmc {
    /// 产物 schema 标识。
    pub schema: String,
    /// 点数。
    pub n: u32,
    /// 维数。
    pub d: u32,
    /// 星偏差（显式声明或 `(log n)^d/n` 估计）。
    pub star_discrepancy: f64,
    /// Koksma–Hlawka 误差界（若给变差）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub koksma_hlawka_bound: Option<f64>,
    /// MC 的 `1/√n` 对照。
    pub mc_rate: f64,
    /// QMC/MC 误差率比。
    pub rate_ratio: f64,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, QmcError> {
    atlas_compute::eval_scalar(name, args).map_err(QmcError::from)
}

impl From<atlas_compute::ExecFailure> for QmcError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        QmcError::Undetermined(failure.reason().to_string())
    }
}

/// Sobol/Halton 型星偏差估计 `(log n)^d / n`：数学定义唯一来源是公式 `qmc_sobol_discrepancy`。
pub fn sobol_star_discrepancy(n: u32, d: u32) -> Result<f64, QmcError> {
    if n < 2 {
        return Err(QmcError::undetermined("n_invalid: 点数必须 ≥ 2"));
    }
    if d == 0 {
        return Err(QmcError::undetermined("d_zero: 维数必须 ≥ 1"));
    }
    eval_scalar(
        "qmc_sobol_discrepancy",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(d as f64),
        ],
    )
}

/// MC 误差率 `1/√n`：数学定义唯一来源是公式 `qmc_mc_rate`。
pub fn mc_rate(n: u32) -> Result<f64, QmcError> {
    if n == 0 {
        return Err(QmcError::undetermined("n_zero: 点数必须 ≥ 1"));
    }
    eval_scalar("qmc_mc_rate", &[atlas_formula::Value::Scalar(n as f64)])
}

/// Koksma–Hlawka 误差界 `V(f)·D*_n`：数学定义唯一来源是公式 `qmc_koksma_hlawka`。
pub fn koksma_hlawka_bound(variation: f64, star_discrepancy: f64) -> Result<f64, QmcError> {
    if !(variation >= 0.0) || !variation.is_finite() {
        return Err(QmcError::undetermined(format!(
            "variation_invalid: V(f) = {variation} 必须非负有限"
        )));
    }
    if !(star_discrepancy >= 0.0) || !star_discrepancy.is_finite() {
        return Err(QmcError::undetermined(format!(
            "discrepancy_invalid: D* = {star_discrepancy} 必须非负有限"
        )));
    }
    eval_scalar(
        "qmc_koksma_hlawka",
        &[
            atlas_formula::Value::Scalar(variation),
            atlas_formula::Value::Scalar(star_discrepancy),
        ],
    )
}

/// 由请求产出 QMC 差异度读数。
pub fn evaluate_qmc(request: &QmcRequest) -> Result<Qmc, QmcError> {
    let discrepancy = match request.star_discrepancy {
        Some(value) => {
            if !(value >= 0.0) || !value.is_finite() {
                return Err(QmcError::undetermined(format!(
                    "discrepancy_invalid: D* = {value} 必须非负有限"
                )));
            }
            value
        }
        None => sobol_star_discrepancy(request.n, request.d)?,
    };
    let kh = match request.variation {
        Some(v) => Some(koksma_hlawka_bound(v, discrepancy)?),
        None => None,
    };
    let mc = mc_rate(request.n)?;
    let rate_ratio = eval_scalar(
        "qmc_rate_ratio",
        &[
            atlas_formula::Value::Scalar(discrepancy),
            atlas_formula::Value::Scalar(mc),
        ],
    )?;
    Ok(Qmc {
        schema: SCHEMA_QMC.into(),
        n: request.n,
        d: request.d,
        star_discrepancy: discrepancy,
        koksma_hlawka_bound: kh,
        mc_rate: mc,
        rate_ratio,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "qmc_discrepancy",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "star_discrepancy": "qmc_sobol_discrepancy",
                "koksma_hlawka_bound": "qmc_koksma_hlawka",
                "mc_rate": "qmc_mc_rate",
                "rate_ratio": "qmc_rate_ratio",
            },
            "note": "显式 V(f)/D*/n/d 上的 Koksma–Hlawka 界与 MC 对照；不生成点集。\
                     star_discrepancy 的绑定只在缺显式 D* 时生效；显式 D* 是声明回显",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn qmc_request_schema() -> &'static str {
    SCHEMA_QMC_REQUEST
}
