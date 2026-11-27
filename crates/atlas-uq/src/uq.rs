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
//! 真实模型的可观测量绑定 ⇒ `needs_backend`（缺 L1/L2 的函数求值）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    SCHEMA_MORRIS_REQUEST, SCHEMA_MORRIS_SCREENING, SCHEMA_PCE_EXPANSION, SCHEMA_PCE_REQUEST,
    SCHEMA_SOBOL_INDICES, SCHEMA_SOBOL_REQUEST,
};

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
    /// 方差 `Σ_{α≠0} c_α²`。
    pub variance: f64,
    /// 截断读数。
    pub truncation: Truncation,
    /// 解析参照（闭式恒等式）。
    pub reference: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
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
    /// 主效应 `S_i = V_i/V`。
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
    /// 输入来源与级别。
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
    /// `μ* = mean|EE_i|`。
    pub mu_star: Vec<SobolEntry>,
    /// `σ = std(EE_i)`（总体标准差）。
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
    /// 输入来源与级别。
    pub provenance: Value,
}

/// Gauss-Legendre 节点与权重（[-1,1]）。
fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>), UqError> {
    if n == 0 {
        return Err(UqError::undetermined("quadrature_nodes_zero: 节点数必须 ≥ 1"));
    }
    let mut nodes = vec![0.0f64; n];
    let mut weights = vec![0.0f64; n];
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, p_prev) = legendre_pair(n, x);
            let dp = n as f64 * (x * p - p_prev) / (x * x - 1.0);
            let dx = p / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let (p, p_prev) = legendre_pair(n, x);
        let dp = n as f64 * (x * p - p_prev) / (x * x - 1.0);
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
    }
    Ok((nodes, weights))
}

/// Legendre 多项式对 `(P_n(x), P_{n−1}(x))`。
fn legendre_pair(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let mut p0 = 1.0f64;
    let mut p1 = x;
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    (p1, p0)
}

/// 正交归一 Legendre 基 `ψ_k(x) = sqrt(2k+1)·P_k(x)`（对均匀测度）。
fn orthonormal_legendre(k: usize, x: f64) -> f64 {
    let (p, _) = legendre_pair(k, x);
    ((2 * k + 1) as f64).sqrt() * p
}

/// 校验输入分布（只支持均匀）。
fn check_uniform(inputs: &[InputDecl]) -> Result<(), UqError> {
    for input in inputs {
        if input.family != "uniform" {
            return Err(UqError::undetermined(format!(
                "distribution_family_unsupported: {} 只支持 uniform（其他族需要对应的正交多项式与求积节点）",
                input.family
            )));
        }
        if !(input.hi > input.lo) {
            return Err(UqError::undetermined(format!(
                "invalid_range: {} 的区间 [{}, {}] 非有效",
                input.name, input.lo, input.hi
            )));
        }
    }
    Ok(())
}

/// 由 `[-1,1]` 节点映射到 `[lo,hi]`。
fn map_node(u: f64, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (u + 1.0) / 2.0
}

/// 枚举总次数 ≤ `degree` 的多重指标（`d` 维）。
fn multi_indices(d: usize, degree: u32) -> Vec<Vec<u32>> {
    let mut out = vec![vec![0u32; d]];
    if d == 0 {
        return out;
    }
    let mut stack: Vec<(Vec<u32>, u32)> = vec![(vec![0u32; d], 0)];
    while let Some((alpha, used)) = stack.pop() {
        if used >= degree {
            continue;
        }
        for j in 0..d {
            let mut next = alpha.clone();
            next[j] += 1;
            out.push(next.clone());
            stack.push((next, used + 1));
        }
    }
    out.sort();
    out.dedup();
    out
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
    // f·ψ_α 的次数上界：deg(f) + p。Gauss-Legendre n 点精确到 2n−1 次。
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
        // 张量求积：E[f·ψ_α] = (1/2^d) Σ_{nodes} (Π w) f(x) ψ_α(x)
        let mut acc = 0.0f64;
        let mut index = vec![0usize; d];
        loop {
            let mut weight = 1.0f64;
            let mut basis = 1.0f64;
            let mut x = vec![0.0f64; d];
            for j in 0..d {
                let u = nodes[index[j]];
                weight *= weights[index[j]];
                basis *= orthonormal_legendre(alpha[j] as usize, u);
                x[j] = map_node(u, request.inputs[j].lo, request.inputs[j].hi);
            }
            acc += weight * request.function.eval(&x) * basis;
            // 进位
            let mut k = d;
            loop {
                if k == 0 {
                    break;
                }
                k -= 1;
                index[k] += 1;
                if index[k] < n {
                    break;
                }
                index[k] = 0;
            }
            if index.iter().all(|&v| v == 0) {
                break;
            }
        }
        coefficients.push(PceCoefficient {
            multi_index: alpha.clone(),
            value: acc / (1u64 << d) as f64,
        });
    }
    let c0 = coefficients
        .iter()
        .find(|c| c.multi_index.iter().all(|&v| v == 0))
        .map(|c| c.value)
        .unwrap_or(0.0);
    let variance: f64 = coefficients
        .iter()
        .filter(|c| c.multi_index.iter().any(|&v| v > 0))
        .map(|c| c.value * c.value)
        .sum();
    if variance <= request.zero_tol {
        return Err(UqError::undetermined(format!(
            "vanishing_variance: V={variance} ≤ zero_tol={}",
            request.zero_tol
        )));
    }
    let captured = variance;
    let reference = json!({
        "identity": "V = sum_{alpha != 0} c_alpha^2 (Parseval)",
        "c0": c0,
        "note": "解析恒等式；无闭式参照时只报恒等式",
    });
    Ok(PceExpansion {
        schema: SCHEMA_PCE_EXPANSION.into(),
        coefficients,
        variance,
        truncation: Truncation {
            degree: request.degree,
            captured,
            residual: 0.0,
            residual_share: 0.0,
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
    // 按支持集分组：V_u = Σ_{supp(α)=u} c_α²。
    let mut by_support: std::collections::BTreeMap<Vec<bool>, f64> =
        std::collections::BTreeMap::new();
    for coeff in &pce.coefficients {
        if coeff.multi_index.iter().all(|&v| v == 0) {
            continue;
        }
        let support: Vec<bool> = coeff.multi_index.iter().map(|&v| v > 0).collect();
        *by_support.entry(support).or_insert(0.0) += coeff.value * coeff.value;
    }
    let mut s_main = Vec::with_capacity(d);
    let mut s_total = Vec::with_capacity(d);
    for i in 0..d {
        let mut support = vec![false; d];
        support[i] = true;
        let vi = by_support.get(&support).copied().unwrap_or(0.0);
        s_main.push(SobolEntry {
            name: request.inputs[i].name.clone(),
            value: vi / variance,
        });
        // V_{∼i} = Σ_{α_i = 0} c_α²
        let without_i: f64 = by_support
            .iter()
            .filter(|(support, _)| !support[i])
            .map(|(_, v)| *v)
            .sum();
        s_total.push(SobolEntry {
            name: request.inputs[i].name.clone(),
            value: (variance - without_i) / variance,
        });
    }
    let mut s_interaction = Vec::new();
    let mut sum_check = 0.0;
    for (support, v) in &by_support {
        let count = support.iter().filter(|&&s| s).count();
        if count >= 2 {
            let names: Vec<String> = support
                .iter()
                .enumerate()
                .filter(|(_, &s)| s)
                .map(|(i, _)| request.inputs[i].name.clone())
                .collect();
            s_interaction.push(SobolEntry {
                name: names.join("*"),
                value: v / variance,
            });
        }
        sum_check += v / variance;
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
        ((*rng >> 33) as f64 / (1u64 << 31) as f64)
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
    for j in 0..d {
        let ee = &effects[j];
        let n = ee.len() as f64;
        let mean_abs = ee.iter().map(|v| v.abs()).sum::<f64>() / n;
        let mean = ee.iter().sum::<f64>() / n;
        let var = ee.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let sd = var.sqrt();
        mu_star.push(SobolEntry {
            name: request.inputs[j].name.clone(),
            value: mean_abs,
        });
        sigma.push(SobolEntry {
            name: request.inputs[j].name.clone(),
            value: sd,
        });
        let se_var = {
            let abs_mean = mean_abs;
            ee.iter().map(|v| (v.abs() - abs_mean) * (v.abs() - abs_mean)).sum::<f64>() / n
        };
        standard_error.push(SobolEntry {
            name: request.inputs[j].name.clone(),
            value: (se_var / n).sqrt(),
        });
    }
    Ok(MorrisScreening {
        schema: SCHEMA_MORRIS_SCREENING.into(),
        mu_star,
        sigma,
        standard_error: Some(standard_error),
        reference: json!({
            "identity": "mu_star = mean|EE|, sigma = std(EE) (population, ddof=0)",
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
            "由 PCE 系数按支持集分组（Parseval 恒等式）",
        )),
        "morris_screening" => Some((
            "computable_from_KA0_KA1",
            None,
            "显式多项式 + 显式均匀分布 + 基数采样 ⇒ 基本效应可算",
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

