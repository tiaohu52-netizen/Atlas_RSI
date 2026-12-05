//! 随机化数值线性代数（K 系列 K12 裁决接入）。
//!
//! K12 的裁决是 `schema`：对象是「给定显式奇异值谱与秩预算 `k`，随机化范围查找器的近似误差
//! 能否由概率界（Halko–Martinsson–Tropp）与 Johnson–Lindenstrauss 引理闭式给出，并与
//! Eckart–Young 确定性最优界比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的奇异值谱与秩预算。本模块不读 safetensors/GGUF payload，
//! 不加载任何模型；真实模型的谱 ⇒ `needs_backend`（缺 L1 `weights.spectrum`）。
//!
//! # 诚实边界
//!
//! `p < 2` ⇒ `undetermined(oversampling_too_small)`（HMT 界要求 `p > 1`）；
//! 谱长 = `k`（无尾部）⇒ `undetermined(no_tail)`；`σ_k = 0` 时幂迭代改进因子无定义 ⇒
//! `undetermined(spectral_gap_degenerate)`；JL 的 `c ≤ 0` ⇒ `undetermined`。
//! **不发明界**：幂迭代改进因子是 HMT §10.5 的谱间隙启发式，单独登记、不并进定理界。
//!
//! # 公式单一实现
//!
//! 三个标量闭式量（HMT oversampling 因子 / 幂迭代谱间隙因子 / JL 失败概率）的数学定义
//! 唯一来源是公式 `randnla_hmt_factor` / `randnla_power_iteration_factor` / `randnla_jl_failure`，
//! 生产路径经 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式。
//! **刻意未登记**（`atlas-formula/tests/randnla.rs` 钉住）：Eckart–Young 尾部切片求和、
//! HMT 完整界的合成、price_of_randomness —— 这三者由本 crate 单一实现，不是影子算式。
//! 幂迭代因子的登记形式是 `exp(2q·ln(σ_{k+1}/σ_k))`，定义域要求 `σ_{k+1} > 0`；
//! 零尾奇异值 ⇒ `undetermined(spectral_gap_degenerate)`，不手写 0 顶替。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_RANDNLA_BOUND, SCHEMA_RANDNLA_BOUND_REQUEST};

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RandnlaError> {
    atlas_compute::eval_scalar(name, args).map_err(RandnlaError::from)
}

impl From<atlas_compute::ExecFailure> for RandnlaError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RandnlaError::Undetermined(failure.reason().to_string())
    }
}

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RandnlaError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的谱测量。
    NeedsBackend(String),
}

impl RandnlaError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        RandnlaError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        RandnlaError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        RandnlaError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            RandnlaError::Missing(reason)
            | RandnlaError::Undetermined(reason)
            | RandnlaError::NeedsBackend(reason) => reason,
        }
    }
}

/// 范数选择。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundNorm {
    /// Frobenius 范数（HMT 定理 10.7 形式）。
    Frobenius,
    /// 谱范数（确定性参照用）。
    Spectral,
}

/// 谱端口的调用方声明（E2 接线）：谱来自 `weights.spectrum`，`k`/`p`/`q` 是调用方决策。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RandnlaParams {
    /// 契约标识（serde default：装配层不必手填）。
    #[serde(default = "default_params_schema")]
    pub schema: String,
    /// 目标秩 `k`。
    pub k: u32,
    /// oversampling `p`。
    pub oversampling: u32,
    /// 幂迭代次数 `q`。
    #[serde(default)]
    pub power_iterations: u32,
    /// JL 引理参数 `ε`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_epsilon: Option<f64>,
    /// JL 投影维数 `m`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_dim: Option<u32>,
    /// JL 常数 `c`（输入，不写死）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_constant: Option<f64>,
}

/// 谱端口的最小读取视图（与 atlas-lowrank::SpectrumPort 同形；装配层用 serde
/// 从 `atlas.weight_spectrum/1` 反序列化，避免本 crate 依赖 atlas-weights）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpectrumPort {
    /// 契约标识（`atlas.weight_spectrum/1`）。
    pub schema: String,
    /// 降序奇异值。
    pub singular_values: Vec<f64>,
}

/// 由 `weights.spectrum` 产物 + 调用方声明装配请求（E2 单一实现；降序契约再验一次）。
fn default_params_schema() -> String {
    crate::SCHEMA_RANDNLA_BOUND_PARAMS.into()
}

/// 由谱端口与调用方声明装配随机化 NLA 请求；谱须非空、非负、降序，违例即具名拒绝且不静默重排。
pub fn request_from_spectrum(
    spectrum: &SpectrumPort,
    params: &RandnlaParams,
) -> Result<RandnlaRequest, String> {
    let values = &spectrum.singular_values;
    if values.is_empty() {
        return Err("spectrum.singular_values 为空".into());
    }
    let mut previous = f64::INFINITY;
    for value in values {
        if !value.is_finite() || *value < 0.0 {
            return Err(format!("spectrum 含非有限/负奇异值 {value}"));
        }
        if *value > previous {
            return Err("spectrum 非降序：randnla 契约要求降序谱".into());
        }
        previous = *value;
    }
    Ok(RandnlaRequest {
        singular_values: values.clone(),
        k: params.k,
        oversampling: params.oversampling,
        power_iterations: params.power_iterations,
        jl_epsilon: params.jl_epsilon,
        jl_dim: params.jl_dim,
        jl_constant: params.jl_constant,
    })
}

/// 请求（输入端口 `atlas.randnla_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RandnlaRequest {
    /// 奇异值谱（降序）。
    pub singular_values: Vec<f64>,
    /// 目标秩 `k`。
    pub k: u32,
    /// oversampling `p`（`l = k + p`）。
    pub oversampling: u32,
    /// 幂迭代次数 `q`（只影响谱间隙改进因子，不改进定理界本身）。
    #[serde(default)]
    pub power_iterations: u32,
    /// JL 引理参数 `ε`（缺省不报 JL 读数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_epsilon: Option<f64>,
    /// JL 引理参数 `m`（投影维数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_dim: Option<u32>,
    /// JL 常数 `c`（**输入，不写死**）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_constant: Option<f64>,
}

/// 读数（产物 `atlas.randnla_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RandnlaBound {
    /// 产物 schema 标识。
    pub schema: String,
    /// 确定性最优界（Eckart–Young，K2 的口径）。
    pub deterministic_bound: f64,
    /// 所用范数。
    pub norm: String,
    /// HMT 概率界（Frobenius 形式）。
    pub hmt_bound: f64,
    /// 随机化的「价格」= `hmt_bound / deterministic_bound`。
    pub price_of_randomness: f64,
    /// 谱间隙改进因子 `(σ_{k+1}/σ_k)^{2q}`（启发式，HMT §10.5）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_iteration_factor: Option<f64>,
    /// JL 失败概率 `2·exp(−c·ε²·m)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl_failure_probability: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// Eckart–Young 确定性最优界。
///
/// **不是公式语言里的量**：尾部 `sqrt(Σ_{j>k} σ_j²)` 需要从第 k 项到末尾的切片求和，
/// `randnla_ey_tail_frobenius` 刻意未登记；本函数是它的唯一实现。
pub fn eckart_young_bound(sigma: &[f64], k: u32, norm: BoundNorm) -> Result<f64, RandnlaError> {
    if sigma.len() <= k as usize {
        return Err(RandnlaError::undetermined(format!(
            "no_tail: 谱长 {} ≤ k={k} ⇒ 无尾部可截",
            sigma.len()
        )));
    }
    let tail = &sigma[k as usize..];
    match norm {
        BoundNorm::Frobenius => Ok(tail.iter().map(|v| v * v).sum::<f64>().sqrt()),
        BoundNorm::Spectral => Ok(tail.first().copied().unwrap_or(0.0)),
    }
}

/// HMT 概率界（Halko–Martinsson–Tropp 定理 10.7 的 Frobenius 形式）
/// `E‖A − QQᵀA‖_F ≤ sqrt(1 + k/(p−1))·sqrt(Σ_{j>k} σ_j²)`，要求 `p ≥ 2`。
///
/// oversampling 因子的数学定义唯一来源是公式 `randnla_hmt_factor`；与尾部界的**合成**
/// （`randnla_hmt_bound`）刻意未登记为公式，由本函数单一实现，不再抄一份因子算式。
pub fn hmt_frobenius_bound(sigma: &[f64], k: u32, oversampling: u32) -> Result<f64, RandnlaError> {
    if oversampling < 2 {
        return Err(RandnlaError::undetermined(format!(
            "oversampling_too_small: p={oversampling} < 2（HMT 界要求 p > 1）"
        )));
    }
    let ey = eckart_young_bound(sigma, k, BoundNorm::Frobenius)?;
    let factor = eval_scalar(
        "randnla_hmt_factor",
        &[
            atlas_formula::Value::Scalar(k as f64),
            atlas_formula::Value::Scalar(oversampling as f64),
        ],
    )?;
    Ok(factor * ey)
}

/// 谱间隙改进因子 `(σ_{k+1}/σ_k)^{2q}`（HMT §10.5 的启发式；`σ_k = 0` ⇒ 无定义）。
///
/// 数学定义唯一来源是公式 `randnla_power_iteration_factor`（登记形式 `exp(2q·ln(σ_{k+1}/σ_k))`），
/// 生产路径经求值器取值。该登记形式的定义域要求 `σ_{k+1} > 0`：零尾奇异值 ⇒ 如实
/// `undetermined(spectral_gap_degenerate)`，不手写 0 顶替。
pub fn power_iteration_factor(sigma: &[f64], k: u32, q: u32) -> Result<f64, RandnlaError> {
    if k == 0 || sigma.len() < k as usize + 1 {
        return Err(RandnlaError::undetermined(
            "spectral_gap_degenerate: k=0 或谱长不足 ⇒ 比值无定义",
        ));
    }
    let sigma_k = sigma[(k - 1) as usize];
    let sigma_k1 = sigma[k as usize];
    if sigma_k <= 0.0 {
        return Err(RandnlaError::undetermined(format!(
            "spectral_gap_degenerate: σ_k = {sigma_k} ≤ 0 ⇒ 比值无定义"
        )));
    }
    if sigma_k1 <= 0.0 {
        return Err(RandnlaError::undetermined(format!(
            "spectral_gap_degenerate: σ_(k+1) = {sigma_k1} ≤ 0 ⇒ 登记公式 exp(2q·ln(σ_(k+1)/σ_k)) 的定义域要求正比值"
        )));
    }
    eval_scalar(
        "randnla_power_iteration_factor",
        &[
            atlas_formula::Value::Scalar(sigma_k1),
            atlas_formula::Value::Scalar(sigma_k),
            atlas_formula::Value::Scalar(q as f64),
        ],
    )
}

/// Johnson–Lindenstrauss 失败概率 `2·exp(−c·ε²·m)`：数学定义唯一来源是公式
/// `randnla_jl_failure`，生产路径经求值器取值。
pub fn jl_failure_probability(eps: f64, m: u32, c: f64) -> Result<f64, RandnlaError> {
    if !(eps > 0.0 && eps < 1.0) {
        return Err(RandnlaError::undetermined(format!(
            "jl_epsilon_invalid: ε={eps} 不在 (0,1)"
        )));
    }
    if m == 0 {
        return Err(RandnlaError::undetermined("jl_dim_zero: m 必须 ≥ 1"));
    }
    if !(c > 0.0 && c.is_finite()) {
        return Err(RandnlaError::undetermined(format!(
            "jl_constant_invalid: c={c} 必须为正有限"
        )));
    }
    eval_scalar(
        "randnla_jl_failure",
        &[
            atlas_formula::Value::Scalar(eps),
            atlas_formula::Value::Scalar(m as f64),
            atlas_formula::Value::Scalar(c),
        ],
    )
}

/// 由请求产出随机化 NLA 界读数。
pub fn evaluate_randnla(request: &RandnlaRequest) -> Result<RandnlaBound, RandnlaError> {
    if request.k == 0 {
        return Err(RandnlaError::undetermined("k_zero: 目标秩 k 必须 ≥ 1"));
    }
    for &value in &request.singular_values {
        if !value.is_finite() || value < 0.0 {
            return Err(RandnlaError::undetermined(format!(
                "sigma_invalid: 奇异值必须非负有限，收到 {value}"
            )));
        }
    }
    // 定理按降序谱陈述；乱序时 tail 与 σ_k 都会取错，不做静默排序。
    if request
        .singular_values
        .windows(2)
        .any(|pair| pair[0] < pair[1])
    {
        return Err(RandnlaError::undetermined(
            "sigma_not_descending: 奇异值谱必须按非增序给出（不静默重排）",
        ));
    }
    let norm = BoundNorm::Frobenius;
    let deterministic = eckart_young_bound(&request.singular_values, request.k, norm)?;
    let hmt = hmt_frobenius_bound(&request.singular_values, request.k, request.oversampling)?;
    // 价格 = hmt / deterministic：合成量 `randnla_price_of_randomness` 刻意未登记为公式，
    // 由本函数单一实现（两个操作数都已是公式/尾部界的取值，不再抄算式）。
    let price = hmt / deterministic;
    let factor = if request.power_iterations == 0 {
        None
    } else {
        match power_iteration_factor(
            &request.singular_values,
            request.k,
            request.power_iterations,
        ) {
            Ok(value) => Some(value),
            // 登记过的诚实边界：谱间隙退化 ⇒ 不报这条启发式读数，主读数不受影响。
            Err(error) if error.reason().starts_with("spectral_gap_degenerate") => None,
            // 其余任何失败（含公式未登记 / 求值失败）如实上抛，不吞成 None。
            Err(error) => return Err(error),
        }
    };
    let jl = match (request.jl_epsilon, request.jl_dim, request.jl_constant) {
        (Some(eps), Some(m), Some(c)) => Some(jl_failure_probability(eps, m, c)?),
        _ => None,
    };
    Ok(RandnlaBound {
        schema: SCHEMA_RANDNLA_BOUND.into(),
        deterministic_bound: deterministic,
        norm: "F".into(),
        hmt_bound: hmt,
        price_of_randomness: price,
        power_iteration_factor: factor,
        jl_failure_probability: jl,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "randnla_hmt_bound",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "hmt_bound": "randnla_hmt_factor",
                "power_iteration_factor": "randnla_power_iteration_factor",
                "jl_failure_probability": "randnla_jl_failure",
            },
            "note": "显式奇异值谱上的概率界；不读 payload、不构造矩阵。\
                     hmt_bound 绑定的是 oversampling 因子公式，与 Eckart–Young 尾部的乘积、\
                     price_of_randomness 与尾部求和都刻意未登记为公式，由本 crate 单一实现",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn randnla_bound_request_schema() -> &'static str {
    SCHEMA_RANDNLA_BOUND_REQUEST
}

