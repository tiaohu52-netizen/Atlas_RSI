//! 常微分方程数值方法的稳定域与刚性（K 系列 K24 裁决接入）。
//!
//! K24 的裁决是 `schema`：对象是「给定显式 Butcher 表/线性多步系数，方法的稳定域、A/L/B-稳定性
//! 与阶条件能否闭式给出，并判定给定 ODE 的刚性比与步长上限」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的稳定函数系数、特征值与步长参数。本模块不读 payload，不加载任何模型，
//! 不执行 ODE 积分。
//!
//! # 诚实边界
//!
//! A-稳定性判据 `|R(z)| ≤ 1`（Re z < 0）、Dahlquist 第二障碍（A-稳定线性多步阶 ≤ 2）与
//! 显式 Euler 稳定域 `h·|λ| ≤ 2` 是标准结果。**Butcher 阶条件（1–4 阶 8 棵 rooted tree，
//! Hairer & Wanner II §II.3）由本 crate 单一实现逐树判定**（矩阵归约：矩阵-向量乘 + 求和；
//! 公式语言没有矩阵内核，与 csrec 的互相干同一类）；5 阶及以上的 17 棵树未登记，
//! `checked_up_to = 4` 如实声明。请求阶条件但表/容差不齐 ⇒ `undetermined` 并逐项点名缺什么。
//! `|λ_slow| = 0` ⇒ `undetermined(stiffness_degenerate)`。与 **K7**（标量更新映射）、
//! **K4**（Euler 连续化）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ODESTAB, SCHEMA_ODESTAB_REQUEST};

/// Dahlquist 第二障碍：A-稳定线性多步法的最高阶。
pub const DAHLQUIST_BARRIER: u32 = 2;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OdeStabError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L5 的 ODE。
    NeedsBackend(String),
}

impl OdeStabError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        OdeStabError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        OdeStabError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        OdeStabError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            OdeStabError::Missing(reason)
            | OdeStabError::Undetermined(reason)
            | OdeStabError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.odestab_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OdeStabRequest {
    /// 稳定函数 `R(z)` 的多项式系数（升幂）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability_coeffs: Option<Vec<f64>>,
    /// 查询点实部。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_real: Option<f64>,
    /// 查询点虚部。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_imag: Option<f64>,
    /// 刚性比：快/慢特征值模。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_fast: Option<f64>,
    /// 慢特征值模。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda_slow: Option<f64>,
    /// 显式方法的步长上限常数（Euler 为 2）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_constant: Option<f64>,
    /// 是否请求 Butcher 阶条件（显式表 `(A, b, c)` + `order_tolerance` 齐全时逐树判定）。
    #[serde(default)]
    pub request_order_conditions: bool,
    /// Butcher 表的 `A`（s×s 行优先；显式表下三角为 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub butcher_a: Option<Vec<Vec<f64>>>,
    /// Butcher 表的权重 `b`（长度 s）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub butcher_b: Option<Vec<f64>>,
    /// Butcher 表的节点 `c`（长度 s）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub butcher_c: Option<Vec<f64>>,
    /// 阶条件残差的判满容差（必须显式给出，Atlas 不预置数值阈值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_tolerance: Option<f64>,
}

/// 读数（产物 `atlas.odestab/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OdeStab {
    /// 产物 schema 标识。
    pub schema: String,
    /// Dahlquist 第二障碍（A-稳定线性多步最高阶）。
    pub dahlquist_barrier: u32,
    /// `|R(z)|`（若给出系数与查询点）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability_magnitude: Option<f64>,
    /// A-稳定判据是否成立（`|R(z)| ≤ 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a_stable_at_point: Option<bool>,
    /// 刚性比（若给出特征值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiffness_ratio: Option<f64>,
    /// 显式步长上限（若给出步长常数与快特征值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_limit: Option<f64>,
    /// Butcher 阶条件逐树判定（若给出显式表与容差；1–4 阶 8 棵 rooted tree）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub butcher_order_conditions: Option<ButcherOrderConditions>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 一棵 rooted-tree 阶条件的残差与判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrderConditionResidual {
    /// 该树对应的阶。
    pub order: u32,
    /// 树的标准记号（Hairer & Wanner II §II.3 命名）。
    pub tree: String,
    /// `Σ … − 右端` 的残差；`|residual| ≤ tolerance` 即满足。
    pub residual: f64,
    /// 是否满足（调用方声明的容差内）。
    pub satisfied: bool,
}

/// Butcher 阶条件判定结果（1–4 阶的 8 棵 rooted tree 全查）。
///
/// 这是**矩阵归约**（矩阵-向量乘 + 求和），与 csrec 的互相干同一类：公式语言没有
/// 矩阵内核，由本 crate 单一实现；逐树残差内嵌，判定可独立复算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ButcherOrderConditions {
    /// 查到的最高阶（本实现登记到 4）。
    pub checked_up_to: u32,
    /// 方法阶：全部条件连续满足的最高阶。
    pub order: u32,
    /// 判满容差（调用方声明，原样回显）。
    pub tolerance: f64,
    /// 逐树残差（按阶、树序排列）。
    pub conditions: Vec<OrderConditionResidual>,
}

/// Butcher 阶条件（显式表，1–4 阶 8 棵 rooted tree，Hairer & Wanner II §II.3）：
/// `Σb = 1`；`Σ b c = 1/2`；`Σ b c² = 1/3`、`Σ b (A c) = 1/6`；
/// `Σ b c³ = 1/4`、`Σ b c (A c) = 1/8`、`Σ b (A c²) = 1/12`、`Σ b (A (A c)) = 1/24`，
/// 其中 `(A x)_i = Σ_j a_ij x_j`。5 阶及以上的 17 棵树未登记（逐树多项式膨胀很快，
/// 需要时按同一模板扩表），如实 `checked_up_to = 4`。
pub(crate) fn butcher_order_conditions(
    a: &[Vec<f64>],
    b: &[f64],
    c: &[f64],
    tolerance: f64,
) -> Result<ButcherOrderConditions, OdeStabError> {
    let s = b.len();
    if a.len() != s || c.len() != s {
        return Err(OdeStabError::undetermined(format!(
            "tableau_shape_mismatch: A 有 {} 行、b 长 {s}、c 长 {}；三段必须同为 s×s / s / s",
            a.len(),
            c.len()
        )));
    }
    for (i, row) in a.iter().enumerate() {
        if row.len() != s {
            return Err(OdeStabError::undetermined(format!(
                "tableau_shape_mismatch: A 第 {i} 行长 {}，与 s = {s} 不符",
                row.len()
            )));
        }
    }
    let finite = |x: f64| x.is_finite();
    if !b.iter().all(|&x| finite(x))
        || !c.iter().all(|&x| finite(x))
        || !a.iter().flatten().all(|&x| finite(x))
    {
        return Err(OdeStabError::undetermined(
            "tableau_non_finite: A / b / c 含非有限值，阶条件拒绝求值",
        ));
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(OdeStabError::undetermined(format!(
            "order_tolerance_invalid: tolerance = {tolerance} 必须为正有限"
        )));
    }
    // 矩阵-向量积与内积：本 crate 的单一矩阵归约实现。
    let ax = |x: &[f64]| -> Vec<f64> {
        a.iter()
            .map(|row| row.iter().zip(x).map(|(&aij, &xj)| aij * xj).sum())
            .collect()
    };
    let dot = |u: &[f64], v: &[f64]| -> f64 { u.iter().zip(v).map(|(&x, &y)| x * y).sum() };
    let ac = ax(c);
    let c2: Vec<f64> = c.iter().map(|&ci| ci * ci).collect();
    let ac2 = ax(&c2);
    let aac = ax(&ac);
    let c3: Vec<f64> = c.iter().map(|&ci| ci * ci * ci).collect();
    let c_times_ac: Vec<f64> = c.iter().zip(&ac).map(|(&ci, &aci)| ci * aci).collect();
    let conditions = [
        (1u32, "τ1", dot(b, &vec![1.0; s]) - 1.0),
        (2, "τ2", dot(b, c) - 0.5),
        (3, "τ3,1", dot(b, &c2) - 1.0 / 3.0),
        (3, "τ3,2", dot(b, &ac) - 1.0 / 6.0),
        (4, "τ4,1", dot(b, &c3) - 0.25),
        (4, "τ4,2", dot(b, &c_times_ac) - 0.125),
        (4, "τ4,3", dot(b, &ac2) - 1.0 / 12.0),
        (4, "τ4,4", dot(b, &aac) - 1.0 / 24.0),
    ];
    let residuals: Vec<OrderConditionResidual> = conditions
        .iter()
        .map(|(order, tree, residual)| OrderConditionResidual {
            order: *order,
            tree: (*tree).to_string(),
            residual: *residual,
            satisfied: residual.abs() <= tolerance,
        })
        .collect();
    // 方法阶 = 按阶分组连续判满的最高阶：同阶的兄弟树（τ3,1 / τ3,2 …）必须**全部**
    // 满足才承认这一阶；一棵不满足即停在该阶之前。
    let mut order = 0u32;
    let mut current_level = 0u32;
    let mut level_ok = true;
    for item in &residuals {
        if item.order != current_level {
            if current_level > 0 {
                if level_ok {
                    order = current_level;
                } else {
                    break;
                }
            }
            current_level = item.order;
            level_ok = true;
        }
        if !item.satisfied {
            level_ok = false;
        }
    }
    if current_level > 0 && level_ok {
        order = current_level;
    }
    Ok(ButcherOrderConditions {
        checked_up_to: 4,
        order,
        tolerance,
        conditions: residuals,
    })
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OdeStabError> {
    atlas_compute::eval_scalar(name, args).map_err(OdeStabError::from)
}

impl From<atlas_compute::ExecFailure> for OdeStabError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OdeStabError::Undetermined(failure.reason().to_string())
    }
}

/// 刚性比 `|λ_fast|/|λ_slow|`：数学定义唯一来源是公式 `ode_stiffness_ratio`。
pub fn stiffness_ratio(lambda_fast: f64, lambda_slow: f64) -> Result<f64, OdeStabError> {
    if !lambda_fast.is_finite() || !lambda_slow.is_finite() {
        return Err(OdeStabError::undetermined(
            "eigenvalue_invalid: 特征值必须有限",
        ));
    }
    if lambda_slow == 0.0 {
        return Err(OdeStabError::undetermined(
            "stiffness_degenerate: |λ_slow| = 0 ⇒ 刚性比无定义",
        ));
    }
    eval_scalar(
        "ode_stiffness_ratio",
        &[
            atlas_formula::Value::Scalar(lambda_fast),
            atlas_formula::Value::Scalar(lambda_slow),
        ],
    )
}

/// 显式方法步长上限 `c/|λ_max|`：数学定义唯一来源是公式 `ode_explicit_step_limit`。
pub fn explicit_step_limit(step_constant: f64, lambda_max: f64) -> Result<f64, OdeStabError> {
    if !(step_constant > 0.0) || !step_constant.is_finite() {
        return Err(OdeStabError::undetermined(format!(
            "step_constant_invalid: c = {step_constant} 必须为正有限"
        )));
    }
    if !(lambda_max > 0.0) || !lambda_max.is_finite() {
        return Err(OdeStabError::undetermined(format!(
            "lambda_max_invalid: |λ_max| = {lambda_max} 必须为正有限"
        )));
    }
    eval_scalar(
        "ode_explicit_step_limit",
        &[
            atlas_formula::Value::Scalar(step_constant),
            atlas_formula::Value::Scalar(lambda_max),
        ],
    )
}

/// 稳定函数模 `|R(z)|`（Horner 求值）。
///
/// 需要复数 Horner 循环，公式语言没有循环内核 ⇒ 留在 Rust（`formulas/odestab.atlas`
/// 已如实登记这条边界）；这不是闭式影子算式。
pub fn stability_magnitude(
    coeffs: &[f64],
    z_real: f64,
    z_imag: f64,
) -> Result<f64, OdeStabError> {
    if coeffs.is_empty() {
        return Err(OdeStabError::undetermined(
            "coeffs_empty: 稳定函数系数不能为空",
        ));
    }
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &c in coeffs.iter().rev() {
        let new_re = re * z_real - im * z_imag + c;
        im = re * z_imag + im * z_real;
        re = new_re;
    }
    Ok((re * re + im * im).sqrt())
}

/// 由请求产出 ODE 稳定性读数。
pub fn evaluate_odestab(request: &OdeStabRequest) -> Result<OdeStab, OdeStabError> {
    let mut status = "ready".to_string();
    let mut reason = None;
    // Butcher 阶条件：表 (A, b, c) 与容差齐全 ⇒ 逐树判定；缺哪段如实点名（不猜、
    // 不回退手写阶方程）。
    let order_conditions = if request.request_order_conditions {
        let missing: Vec<&str> = [
            ("butcher_a", request.butcher_a.is_none()),
            ("butcher_b", request.butcher_b.is_none()),
            ("butcher_c", request.butcher_c.is_none()),
            ("order_tolerance", request.order_tolerance.is_none()),
        ]
        .iter()
        .filter(|(_, absent)| *absent)
        .map(|(name, _)| *name)
        .collect();
        if !missing.is_empty() {
            status = "undetermined".into();
            reason = Some(format!(
                "order_conditions_inputs_missing: 请求了阶条件但缺少 {}；显式表 (A, b, c) \
                 与判满容差都必须由调用方声明",
                missing.join(" / ")
            ));
            None
        } else {
            let conditions = butcher_order_conditions(
                request.butcher_a.as_deref().expect("已检查存在"),
                request.butcher_b.as_deref().expect("已检查存在"),
                request.butcher_c.as_deref().expect("已检查存在"),
                request.order_tolerance.expect("已检查存在"),
            )?;
            // 阶没到顶是**判定结果**不是失败：残差逐树内嵌，status 保持 ready；
            // 只有表本身不可判定（形状/非有限/容差非法）才在此 Err 成 undetermined。
            Some(conditions)
        }
    } else {
        None
    };
    let magnitude = match (&request.stability_coeffs, request.z_real, request.z_imag) {
        (Some(coeffs), Some(re), Some(im)) => {
            let m = stability_magnitude(coeffs, re, im)?;
            if m > 1.0 && re < 0.0 && status == "ready" {
                status = "undetermined".into();
                reason = Some(format!(
                    "not_a_stable_at_point: |R({re}+{im}i)| = {m} > 1（Re z < 0）"
                ));
            }
            Some(m)
        }
        _ => None,
    };
    let a_stable = match (magnitude, request.z_real) {
        (Some(m), Some(re)) => Some(m <= 1.0 && re < 0.0),
        _ => None,
    };
    let ratio = match (request.lambda_fast, request.lambda_slow) {
        (Some(f), Some(s)) => Some(stiffness_ratio(f, s)?),
        _ => None,
    };
    let step_limit = match (request.step_constant, request.lambda_fast) {
        (Some(c), Some(l)) => Some(explicit_step_limit(c, l)?),
        _ => None,
    };
    Ok(OdeStab {
        schema: SCHEMA_ODESTAB.into(),
        dahlquist_barrier: DAHLQUIST_BARRIER,
        stability_magnitude: magnitude,
        a_stable_at_point: a_stable,
        stiffness_ratio: ratio,
        step_limit,
        butcher_order_conditions: order_conditions,
        status,
        reason,
        provenance: json!({
            "estimator": "ode_stability_region",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "stiffness_ratio": "ode_stiffness_ratio",
                "step_limit": "ode_explicit_step_limit",
            },
            "note": "显式稳定函数/特征值/步长参数上的稳定域与刚性判据；不执行 ODE 积分。\
                     dahlquist_barrier 是发表定理常量（u32 声明回显），stability_magnitude 需 \
                     Horner 循环、a_stable_at_point 是判据，均不是闭式公式量；\
                     butcher_order_conditions 是矩阵归约（crate 单一实现，1–4 阶 8 棵树）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn odestab_request_schema() -> &'static str {
    SCHEMA_ODESTAB_REQUEST
}
