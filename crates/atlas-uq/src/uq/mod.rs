//! 不确定性量化的数值方法（K 系列 K28 裁决接入）。
//!
//! K28 的裁决是 `schema`：对象是「一族闭式/可算的 UQ 估计量（PCE 系数、Sobol 主/总/交互指数、
//! Morris `μ*`/`σ`、PCE 截断残差）」+「一个可算性分级」+「一组状态语义」。
//! 本模块把裁决落成：
//!
//! - 六份 kind：三份产物（[`PceExpansion`] / [`SobolIndices`] / [`MorrisScreening`]）
//!   与三份输入端口；
//! - 一个 estimator 词表项：`sobol_total_index`（与 `prescribe.variance` 的臂/seed 级方差分解、
//!   `uncertainty.propagate` 的 `first_order_linear`、`population_variance` 均不混）；
//! - 三态 [`UqError`]。
//!
//! # 读数来自公式库
//!
//! `μ*` / `σ` / 方差 / 截断残差 / Sobol 份额**不在本模块里做算术**：每个值都按
//! `formulas/uq.atlas` 的登记行经 `atlas_compute::eval_scalar` 取出，绑定表见
//! [`crate::formula_bindings`]，来源回执写进产物的 `provenance.formula_eval`。
//! 留在纯函数里的只有登记为「公式语言没有对应原语」的部分：张量求积、multi-index 枚举、
//! 支持集分组、确定性采样。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的多项式函数 `f`、显式输入分布声明、维度、次数与样本量。
//! 本模块不读任何权重 payload，不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! 输入分布只支持**均匀**（Legendre 基）；其他族（高斯等）需要额外的正交多项式与求积节点
//! ⇒ `undetermined(distribution_family_unsupported)`，**不硬编码**。
//! `V ≤ zero_tol` ⇒ `undetermined(vanishing_variance)`；`p < 0` / 节点数 < 1 ⇒ `undetermined`。
//! `degree < deg(f)` 时截断残差由被丢掉的正交补方差实算（Parseval），不是常量 0。
//! 非有限读数由公式库点名拒收 ⇒ `undetermined`（不把 NaN / Inf 折成 0，也不当读数交出）。
//! 真实模型的可观测量绑定 ⇒ `needs_backend`（缺 L1/L2 的函数求值）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::eval::{self, EvalReceipts};
use crate::{
    SCHEMA_MORRIS_REQUEST, SCHEMA_MORRIS_SCREENING, SCHEMA_PCE_EXPANSION, SCHEMA_PCE_REQUEST,
    SCHEMA_SOBOL_INDICES, SCHEMA_SOBOL_REQUEST,
};

mod quadrature;

use quadrature::{check_uniform, gauss_legendre, multi_indices, pce_coefficient};

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum UqError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1/L2 的函数求值。
    NeedsBackend(String),
}

impl UqError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        UqError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        UqError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        UqError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            UqError::Missing(reason)
            | UqError::Undetermined(reason)
            | UqError::NeedsBackend(reason) => reason,
        }
    }
}

/// 输入维声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputDecl {
    /// 输入名。
    pub name: String,
    /// 分布族（**只支持 `uniform`**；其他族 ⇒ `undetermined`）。
    pub family: String,
    /// 下界。
    pub lo: f64,
    /// 上界。
    pub hi: f64,
}

/// 显式多项式函数 `f(x) = Σ coeff · Π_j x_j^{multi_index[j]}`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Polynomial {
    /// `(multi_index, coeff)` 项。
    pub terms: Vec<(Vec<u32>, f64)>,
}

impl Polynomial {
    /// 求 `f(x)`。
    pub fn eval(&self, x: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|(alpha, coeff)| {
                let mut product = *coeff;
                for (j, &power) in alpha.iter().enumerate() {
                    product *= x.get(j).copied().unwrap_or(0.0).powi(power as i32);
                }
                product
            })
            .sum()
    }
}

/// PCE 请求（输入端口 `atlas.pce_expansion_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PceRequest {
    /// 显式多项式函数。
    pub function: Polynomial,
    /// 输入维声明。
    pub inputs: Vec<InputDecl>,
    /// 总次数 `p`。
    pub degree: u32,
    /// 每维求积节点数 `n`。
    pub quadrature_nodes: u32,
    /// 零方差容差（**显式声明**）。
    pub zero_tol: f64,
}

/// PCE 系数项。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PceCoefficient {
    /// 多重指标。
    pub multi_index: Vec<u32>,
    /// 系数值。
    pub value: f64,
}

/// PCE 截断读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Truncation {
    /// 截断次数。
    pub degree: u32,
    /// 已捕获方差。
    pub captured: f64,
    /// 残差方差。
    pub residual: f64,
    /// 残差占比。
    pub residual_share: f64,
}

/// PCE 展开（产物 `atlas.pce_expansion/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PceExpansion {
    /// 产物 schema 标识。
    pub schema: String,
    /// 系数（含 `c_0 = E[f]`）。
    pub coefficients: Vec<PceCoefficient>,
    /// 方差 `Σ_{α≠0} c_α²`（经公式行 `pce_variance`）。
    pub variance: f64,
    /// 截断读数。
    pub truncation: Truncation,
    /// 解析参照（闭式恒等式与用到的公式行）。
    pub reference: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别（含 `formula_bindings` / `formula_eval`）。
    pub provenance: Value,
}

/// Sobol 请求（输入端口 `atlas.sobol_indices_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SobolRequest {
    /// PCE 展开（`source=pce` 时必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pce: Option<PceExpansion>,
    /// 直接给定的多项式（`source=pce` 时可选，缺省用 `pce`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<Polynomial>,
    /// 输入维声明。
    #[serde(default)]
    pub inputs: Vec<InputDecl>,
    /// 总次数与求积节点数（直接给多项式时用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degree: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 求积节点数；节点数须覆盖多项式与基函数乘积的次数上界，Gauss-Legendre 的 n 点精确到 `2n−1` 次。
    pub quadrature_nodes: Option<u32>,
    /// 零方差容差。
    pub zero_tol: f64,
}

/// 单个 Sobol 指数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SobolEntry {
    /// 维名。
    pub name: String,
    /// 指数值。
    pub value: f64,
}

/// Sobol 指数（产物 `atlas.sobol_indices/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SobolIndices {
    /// 产物 schema 标识。
    pub schema: String,
    /// 方差。
    pub variance: f64,
    /// 主效应 `S_i = V_i/V`（经公式行 `sobol_share`）。
    pub s_main: Vec<SobolEntry>,
    /// 总效应 `S_Ti = (V − V_{∼i})/V`（含交互）。
    pub s_total: Vec<SobolEntry>,
    /// 交互效应 `S_u = V_u/V`，`|u| ≥ 2`。
    pub s_interaction: Vec<SobolEntry>,
    /// 恒等式自检 `Σ_u S_u`。
    pub sum_check: f64,
    /// 解析参照。
    pub reference: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别（含 `formula_bindings` / `formula_eval`）。
    pub provenance: Value,
}

/// Morris 请求（输入端口 `atlas.morris_screening_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MorrisRequest {
    /// 显式多项式函数。
    pub function: Polynomial,
    /// 输入维声明。
    pub inputs: Vec<InputDecl>,
    /// 步长 `Δ`（**输入，不写死**）。
    pub delta: f64,
    /// 基点数 `r`。
    pub n_base_points: u32,
    /// 采样种子。
    pub seed: u64,
}

/// Morris 基本效应（产物 `atlas.morris_screening/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MorrisScreening {
    /// 产物 schema 标识。
    pub schema: String,
    /// `μ* = mean|EE_i|`（经公式行 `morris_mu_star`）。
    pub mu_star: Vec<SobolEntry>,
    /// `σ = std(EE_i)`（总体标准差，经公式行 `morris_sigma`）。
    pub sigma: Vec<SobolEntry>,
    /// `SE(μ*) = std(|EE|)/√r`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<Vec<SobolEntry>>,
    /// 解析参照。
    pub reference: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别（含 `formula_bindings` / `formula_eval`）。
    pub provenance: Value,
}

/// `σ` 的实参口径：先中心化，再交给公式行 `morris_sigma`。
///
/// 登记行是 naive 方差形式 `sqrt(mean(e .* e) − mean(e) * mean(e))`。当 `mean²` 远大于方差
/// （函数带大基线时很常见：`μ ≈ 1e6` 就要抵消 1e12）这条形式会吃掉有效位——实测相对误差
/// 约 6e-3，极端情况下被开方数落到 0 以下、公式库按「负数开方」拒收。
/// 减均值是**同一个恒等变换**（方差对平移不变），不改变 `ddof=0` 与口径，只把抵消移走：
/// 中心化后与迁移前的两遍法逐位一致（实测 `rel = 0.0`），因此这不是改口径。
fn center(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|value| value - mean).collect()
}

/// 由请求产出 PCE 展开。
pub fn evaluate_pce(request: &PceRequest) -> Result<PceExpansion, UqError> {
    check_uniform(&request.inputs)?;
    let d = request.inputs.len();
    if d == 0 {
        return Err(UqError::undetermined("inputs_empty: 没有输入维"));
    }
    if request.degree == 0 {
        return Err(UqError::undetermined("degree_zero: 总次数 p 必须 ≥ 1"));
    }
    let nodes_n = request.quadrature_nodes as usize;
    // f·psi_alpha 的次数上界：deg(f) + p。Gauss-Legendre n 点精确到 2n−1 次。
    let f_degree: u32 = request
        .function
        .terms
        .iter()
        .map(|(alpha, _)| alpha.iter().sum::<u32>())
        .max()
        .unwrap_or(0);
    let required = (f_degree + request.degree + 1) as usize;
    let n = nodes_n.max((required + 1) / 2);
    let (nodes, weights) = gauss_legendre(n)?;

    let alphas = multi_indices(d, request.degree);
    let mut coefficients = Vec::with_capacity(alphas.len());
    for alpha in &alphas {
        coefficients.push(PceCoefficient {
            multi_index: alpha.clone(),
            value: pce_coefficient(
                alpha,
                &request.function,
                &request.inputs,
                &nodes,
                &weights,
            ),
        });
    }
    // 零指标项就是常数项；multi_indices 必含全零指标，这里用空集和表达。
    let c0: f64 = coefficients
        .iter()
        .filter(|c| c.multi_index.iter().all(|&v| v == 0))
        .map(|c| c.value)
        .sum();
    // 方差 = Σ_{alpha != 0} c_alpha²：登记行 `pce_variance(coeffs, c0) = Σ_alpha c_alpha² − c_0²`。
    // 传**全部**系数（含 alpha=0）并把 c0 单独传入：减 c0² 是这条恒等式的一部分，不是我们另算的。
    let kept_values: Vec<f64> = coefficients.iter().map(|c| c.value).collect();
    let variance = eval::vector_with_scalars("pce_variance", &kept_values, &[c0])?;
    if variance <= request.zero_tol {
        return Err(UqError::undetermined(format!(
            "vanishing_variance: V={variance} ≤ zero_tol={}",
            request.zero_tol
        )));
    }
    let captured = variance;
    // 截断残差：完整展开（|alpha| ≤ deg(f)）的方差与保留集之差。
    // 保留集 = |alpha| ≤ degree，完整展开 = |alpha| ≤ deg(f)；deg(f) > degree 时差集非空，
    // 残差必须真算出来——报 0 等于宣称「截断误差为零 / 捕获 100% 方差」，那是假的。
    let dropped: Vec<Vec<u32>> = multi_indices(d, f_degree)
        .into_iter()
        .filter(|alpha| alpha.iter().sum::<u32>() > request.degree)
        .collect();
    let mut full_values = kept_values.clone();
    if !dropped.is_empty() {
        // 完整展开的系数要精确到 deg(f) 级：f·psi_alpha 的次数 ≤ 2·deg(f)，
        // Gauss-Legendre n 点精确到 2n−1 次 ⇒ n ≥ deg(f)+1。
        let drop_n = (f_degree as usize + 1).max(n);
        let (drop_nodes, drop_weights) = if drop_n == n {
            (nodes, weights)
        } else {
            gauss_legendre(drop_n)?
        };
        for alpha in &dropped {
            full_values.push(pce_coefficient(
                alpha,
                &request.function,
                &request.inputs,
                &drop_nodes,
                &drop_weights,
            ));
        }
    }
    let total = eval::vector_with_scalars("pce_variance", &full_values, &[c0])?;
    if total <= 0.0 {
        return Err(UqError::undetermined(format!(
            "vanishing_variance: total V={total} is not positive (captured={captured})"
        )));
    }
    // 残差 = total − captured：登记行 `pce_truncation_residual(captured, total) = total − captured`
    // （确定性恒等式，不是统计残差）。dropped 为空时 total 与 captured 出自同一次调用 ⇒ 恰为 0。
    let residual = eval::scalars("pce_truncation_residual", &[captured, total])?;
    // 残差占比：登记行 `sobol_share(v_u, v) = v_u / v`。
    let residual_share = eval::scalars("sobol_share", &[residual, total])?;
    let reference = json!({
        "identity": "V = sum_{alpha != 0} c_alpha^2 (Parseval)",
        "formula": "pce_variance / pce_truncation_residual / sobol_share",
        "c0": c0,
        "total_variance": total,
        "note": "解析恒等式；无闭式参照时只报恒等式",
    });
    let mut receipts = EvalReceipts::new();
    receipts.record("variance", "pce_variance", variance);
    receipts.record("total_variance", "pce_variance", total);
    receipts.record("truncation_residual", "pce_truncation_residual", residual);
    receipts.record("truncation_residual_share", "sobol_share", residual_share);
    Ok(PceExpansion {
        schema: SCHEMA_PCE_EXPANSION.into(),
        coefficients,
        variance,
        truncation: Truncation {
            degree: request.degree,
            captured,
            residual,
            residual_share,
        },
        reference,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "pce_coefficient",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式多项式 + 显式均匀分布上的张量 Gauss-Legendre 求积；不读 payload、不执行前向",
            "formula_bindings": {
                "variance": "pce_variance",
                "captured_variance": "pce_variance",
                "truncation_residual": "pce_truncation_residual",
                "truncation_residual_share": "sobol_share",
            },
            "formula_eval": receipts.into_value(),
        }),
    })
}

/// 由 PCE 展开产出 Sobol 指数。
pub fn evaluate_sobol(request: &SobolRequest) -> Result<SobolIndices, UqError> {
    let pce = match &request.pce {
        Some(pce) => pce.clone(),
        None => {
            let function = request
                .function
                .as_ref()
                .ok_or_else(|| UqError::missing("pce/function: Sobol 需要 PCE 展开或显式多项式"))?;
            let degree = request
                .degree
                .ok_or_else(|| UqError::missing("degree: 直接给多项式时需要总次数"))?;
            let nodes = request.quadrature_nodes.unwrap_or(8);
            evaluate_pce(&PceRequest {
                function: function.clone(),
                inputs: request.inputs.clone(),
                degree,
                quadrature_nodes: nodes,
                zero_tol: request.zero_tol,
            })?
        }
    };
    if pce.status != "ready" {
        return Err(UqError::undetermined(format!(
            "pce_not_ready: {}",
            pce.reason.unwrap_or_default()
        )));
    }
    let d = request.inputs.len();
    if d == 0 {
        return Err(UqError::undetermined("inputs_empty: 没有输入维"));
    }
    let variance = pce.variance;
    // 份额是比值：分母 V 必须为正。这条守卫保留迁移前的 `vanishing_variance` 理由码，
    // 也不靠公式库的「分母为 0」报错来兜底（那样理由码会变成 invalid/undetermined 的求值错）。
    if !(variance > 0.0) {
        return Err(UqError::undetermined(format!(
            "vanishing_variance: V={variance} ≤ 0；Sobol 份额是 v_u/V，分母为 0 没有定义"
        )));
    }
    // 按支持集分组：V_u = Σ_{supp(alpha)=u} c_alpha²。
    let mut by_support: std::collections::BTreeMap<Vec<bool>, f64> =
        std::collections::BTreeMap::new();
    for coeff in &pce.coefficients {
        if coeff.multi_index.iter().all(|&v| v == 0) {
            continue;
        }
        let support: Vec<bool> = coeff.multi_index.iter().map(|&v| v > 0).collect();
        *by_support.entry(support).or_insert(0.0) += coeff.value * coeff.value;
    }
    let mut receipts = EvalReceipts::new();
    let mut s_main = Vec::with_capacity(d);
    let mut s_total = Vec::with_capacity(d);
    for i in 0..d {
        let mut support = vec![false; d];
        support[i] = true;
        // 支撑集恰好为 {i} 的系数平方和；没有该项时是空集和（0），不是缺测默认值。
        let vi: f64 = by_support
            .iter()
            .filter(|(entry_support, _)| *entry_support == &support)
            .map(|(_, value)| *value)
            .sum();
        let name = request.inputs[i].name.clone();
        // S_i = V_i / V：登记行 `sobol_share(v_u, v)`。
        let s_i = eval::scalars("sobol_share", &[vi, variance])?;
        receipts.record(&format!("s_main.{name}"), "sobol_share", s_i);
        s_main.push(SobolEntry {
            name: name.clone(),
            value: s_i,
        });
        // V_{~i} = Σ_{alpha_i = 0} c_alpha²；分子 V − V_{~i} 是差集（没有登记行），
        // 商由 `sobol_share` 取出。
        let without_i: f64 = by_support
            .iter()
            .filter(|(support, _)| !support[i])
            .map(|(_, v)| *v)
            .sum();
        let numerator = variance - without_i;
        let s_ti = eval::scalars("sobol_share", &[numerator, variance])?;
        receipts.record(&format!("s_total.{name}"), "sobol_share", s_ti);
        s_total.push(SobolEntry { name, value: s_ti });
    }
    let mut s_interaction = Vec::new();
    let mut sum_check = 0.0;
    for (support, value) in &by_support {
        let count = support.iter().filter(|&&s| s).count();
        // S_u = V_u / V：同一条 `sobol_share`。
        let share = eval::scalars("sobol_share", &[*value, variance])?;
        if count >= 2 {
            let names: Vec<String> = support
                .iter()
                .enumerate()
                .filter(|(_, &s)| s)
                .map(|(i, _)| request.inputs[i].name.clone())
                .collect();
            let label = names.join("*");
            receipts.record(&format!("s_interaction.{label}"), "sobol_share", share);
            s_interaction.push(SobolEntry {
                name: label,
                value: share,
            });
        }
        receipts.record("sum_check.term", "sobol_share", share);
        sum_check += share;
    }
    Ok(SobolIndices {
        schema: SCHEMA_SOBOL_INDICES.into(),
        variance,
        s_main,
        s_total,
        s_interaction,
        sum_check,
        reference: pce.reference,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sobol_total_index",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "由 PCE 系数按支持集分组；S_Ti 含交互，与 prescribe.variance / first_order_linear 分列 estimator",
            "formula_bindings": {
                "s_main": "sobol_share",
                "s_total": "sobol_share",
                "s_interaction": "sobol_share",
                "sum_check": "sobol_share",
            },
            "formula_eval": receipts.into_value(),
        }),
    })
}

/// Morris 基本效应：`EE_i = (f(x + Δe_i) − f(x))/Δ`。
pub fn morris_elementary_effects(
    function: &Polynomial,
    inputs: &[InputDecl],
    delta: f64,
    n_base_points: u32,
    seed: u64,
) -> Result<Vec<Vec<f64>>, UqError> {
    check_uniform(inputs)?;
    if !(delta > 0.0 && delta.is_finite()) {
        return Err(UqError::undetermined(format!(
            "delta_invalid: Δ={delta} 必须为正有限"
        )));
    }
    if n_base_points == 0 {
        return Err(UqError::undetermined("n_base_points_zero: 基数 r 必须 ≥ 1"));
    }
    let d = inputs.len();
    // 确定性 LCG（与 K1 同族，可复算）。
    let mut rng = seed | 1;
    let next = |rng: &mut u64| -> f64 {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*rng >> 33) as f64 / (1u64 << 31) as f64
    };
    let mut effects = vec![Vec::with_capacity(n_base_points as usize); d];
    for _ in 0..n_base_points {
        let mut x = vec![0.0f64; d];
        for j in 0..d {
            x[j] = inputs[j].lo + (inputs[j].hi - inputs[j].lo) * next(&mut rng);
        }
        for j in 0..d {
            let mut shifted = x.clone();
            shifted[j] += delta;
            effects[j].push((function.eval(&shifted) - function.eval(&x)) / delta);
        }
    }
    Ok(effects)
}

/// 由请求产出 Morris 筛选读数。
pub fn evaluate_morris(request: &MorrisRequest) -> Result<MorrisScreening, UqError> {
    let effects = morris_elementary_effects(
        &request.function,
        &request.inputs,
        request.delta,
        request.n_base_points,
        request.seed,
    )?;
    let d = request.inputs.len();
    let mut mu_star = Vec::with_capacity(d);
    let mut sigma = Vec::with_capacity(d);
    let mut standard_error = Vec::with_capacity(d);
    let mut receipts = EvalReceipts::new();
    for j in 0..d {
        let ee = &effects[j];
        let n = ee.len() as f64;
        // μ* = mean|EE|：登记行 `morris_mu_star(ee)`。
        let mu = eval::vector_with_scalars("morris_mu_star", ee, &[])?;
        // σ = 总体 std(EE)（ddof=0）：登记行 `morris_sigma`，实参按 two-pass 口径先中心化。
        let sd = eval::vector_with_scalars("morris_sigma", &center(ee), &[])?;
        // SE(μ*) = std(|EE|)/√r：std 部分同样取 `morris_sigma`，1/√r 因子没有登记行。
        let abs_ee: Vec<f64> = ee.iter().map(|v| v.abs()).collect();
        let abs_sd = eval::vector_with_scalars("morris_sigma", &center(&abs_ee), &[])?;
        let name = request.inputs[j].name.clone();
        receipts.record(&format!("mu_star.{name}"), "morris_mu_star", mu);
        receipts.record(&format!("sigma.{name}"), "morris_sigma", sd);
        let se = abs_sd / n.sqrt();
        receipts.record(&format!("standard_error.{name}"), "morris_sigma", se);
        mu_star.push(SobolEntry {
            name: name.clone(),
            value: mu,
        });
        sigma.push(SobolEntry {
            name: name.clone(),
            value: sd,
        });
        standard_error.push(SobolEntry { name, value: se });
    }
    Ok(MorrisScreening {
        schema: SCHEMA_MORRIS_SCREENING.into(),
        mu_star,
        sigma,
        standard_error: Some(standard_error),
        reference: json!({
            "identity": "mu_star = mean|EE|, sigma = std(EE) (population, ddof=0)",
            "formula": "morris_mu_star / morris_sigma",
            "note": "解析参照只在闭式可算时给出；否则只报恒等式",
        }),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "morris_mu_star",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式多项式 + 显式均匀分布上的基数采样（确定性 LCG）；不读 payload、不执行前向",
            "formula_bindings": {
                "mu_star": "morris_mu_star",
                "sigma": "morris_sigma",
                "standard_error_std": "morris_sigma",
            },
            "formula_eval": receipts.into_value(),
        }),
    })
}

/// 解析参照：`f = x1² + x2³` 在 `U[-1,1]²` 上的闭式方差与 Sobol 指数。
pub fn polynomial_reference() -> Value {
    json!({
        "function": "x1^2 + x2^3 on U[-1,1]^2",
        "variance": "73/315",
        "variance_value": 73.0f64 / 315.0,
        "s_main": {"x1": 28.0f64 / 73.0, "x2": 45.0f64 / 73.0},
        "truncation_residual_p2": "4/175",
        "truncation_share_p2": 36.0f64 / 365.0,
        "source": "closed form（K28 demo 实测逐位一致）",
    })
}

/// 解析参照：Morris 基本效应在 `U[-1,1]`、`Δ=1/2` 下的闭式值。
pub fn morris_reference() -> Value {
    json!({
        "delta": 0.5,
        "inputs": "U[-1,1]",
        "x1+x2": {"mu_star": 1.0, "sigma": 0.0},
        "x1*x2": {"mu_star": 0.5, "sigma": 1.0f64 / 3.0f64.sqrt()},
        "x1^2+x2^2": {"mu_star": 17.0 / 16.0, "sigma": 2.0 / 3.0f64.sqrt()},
        "source": "closed form（K28 demo 实测逐位一致）",
    })
}

/// 可算性分级：真实模型的可观测量绑定需要 L1/L2 的函数求值。
pub fn grade(term: &str) -> Option<(&'static str, Option<&'static str>, &'static str)> {
    match term {
        "pce_coefficients" => Some((
            "computable_from_KA0_KA1",
            None,
            "显式多项式 + 显式均匀分布 + 次数/节点数 ⇒ 张量求积精确",
        )),
        "sobol_indices" => Some((
            "computable_from_KA0_KA1",
            None,
            "由 PCE 系数按支持集分组，份比经 sobol_share 登记行（Parseval 恒等式）",
        )),
        "morris_screening" => Some((
            "computable_from_KA0_KA1",
            None,
            "显式多项式 + 显式均匀分布 + 基数采样 ⇒ 基本效应可算，矩经登记行",
        )),
        "model_observable_uq" => Some((
            "needs_backend",
            Some("L2"),
            "真实模型的可观测量需要一次前向的函数求值；本线只接显式多项式",
        )),
        _ => None,
    }
}

/// 请求端口的载荷标识。
pub fn pce_request_schema() -> &'static str {
    SCHEMA_PCE_REQUEST
}

/// 请求端口的载荷标识。
pub fn sobol_request_schema() -> &'static str {
    SCHEMA_SOBOL_REQUEST
}

/// 请求端口的载荷标识。
pub fn morris_request_schema() -> &'static str {
    SCHEMA_MORRIS_REQUEST
}
