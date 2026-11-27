//! 随机化判定的错误预算（M 系列 M19 裁决接入）。
//!
//! M19 的裁决是 `组件`（候选名 `error_budget`）：Atlas 里所有「随机化」的结论
//! 今天都没有错误概率——`provenance` 只按摘要长度分级，却从未给出「两个不同对象
//! 被判为同一」的概率。本模块把那句话变成可计算的。
//!
//! # 与既有 `atlas.error_budget/1` 的划界
//!
//! `atlas.error_budget/1` 这个 kind **已经存在**，由 `atlas-uncertainty` 拥有
//! （数值误差沿推导 DAG 的组合，未声明相关性不假设独立）。本模块**不重新声明**
//! 该 kind（registry 的全局唯一性会拒绝重复），而是补上它的**随机化判定**一侧。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的哈希族声明、采样方案与目标误差。本模块不读任何模型 payload，
//! 不加载任何模型，不生成采样。真实模型摘要 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `CertKind` 的三分（proven / conjectured / sampled）是类型的一部分：同一个数字，
//! 来源强度不同，绝不能混。未声明独立时**拒绝使用需要独立的定理**（Hoeffding /
//! Bernstein / Bennett），可以改用 Markov / Chebyshev / Azuma（更松但不需要独立）。
//! 目标误差 ≤ 0、键数 < 2、非有限参数 ⇒ `undetermined`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ERROR_BUDGET, SCHEMA_ERROR_BUDGET_REQUEST};

/// 模式：通用哈希碰撞预算。
pub const MODE_HASH: &str = "hash";
/// 模式：集中不等式。
pub const MODE_CONCENTRATION: &str = "concentration";
/// 模式：Yao 极小极大。
pub const MODE_YAO: &str = "yao";

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ErrorBudgetError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要真实摘要后端。
    NeedsBackend(String),
}

impl ErrorBudgetError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        ErrorBudgetError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        ErrorBudgetError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        ErrorBudgetError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            ErrorBudgetError::Missing(reason)
            | ErrorBudgetError::Undetermined(reason)
            | ErrorBudgetError::NeedsBackend(reason) => reason,
        }
    }
}

/// 通用哈希族声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HashDecl {
    /// 族：`"carter_wegman"` / `"polynomial"` / `"multiply_shift"`。
    pub family: String,
    /// 摘要位数。
    pub bits: u32,
    /// 键数。
    pub n_keys: u32,
    /// 目标碰撞概率。
    pub target_error: f64,
    /// 来源强度：`"proven"` / `"conjectured"` / `"sampled"`。
    pub cert_kind: String,
    /// 至少 t 次碰撞的概率（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t: Option<u32>,
}

/// 采样方案声明（全部由调用方声明，无默认）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SchemeDecl {
    /// 独立性口径：`"declared"` / `"not_assumed"`。
    pub independence: String,
    /// 单样本取值范围（Hoeffding）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_sample_range: Option<f64>,
    /// 单样本方差上界（Bernstein / Bennett / Chebyshev）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance: Option<f64>,
    /// 单样本绝对值上界 M（Bernstein / Bennett / Chebyshev 松界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
    /// 鞅差上界（Azuma）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub martingale_difference: Option<f64>,
    /// 单样本期望（Markov）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expectation: Option<f64>,
}

/// 集中不等式声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConcentrationDecl {
    /// 不等式：`"hoeffding"` / `"bernstein"` / `"bennett"` / `"azuma"` / `"markov"` / `"chebyshev"`。
    pub inequality: String,
    /// 样本数。
    pub n: u32,
    /// 偏离 ε。
    pub epsilon: f64,
    /// 采样方案。
    pub scheme: SchemeDecl,
}

/// Yao 极小极大声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct YaoDecl {
    /// 输入分布。
    pub distribution: Vec<f64>,
    /// 每个输入上最优确定性算法的代价。
    pub min_deterministic_cost: Vec<f64>,
    /// 某个随机算法的最坏期望代价（可选，用于检验下界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub randomized_worst_case: Option<f64>,
    /// 归一 / 检验容差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

/// 请求（输入端口 `atlas.error_budget_randomized_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorBudgetRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 模式：`"hash"` / `"concentration"` / `"yao"`。
    pub mode: String,
    /// 通用哈希声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<HashDecl>,
    /// 集中不等式声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concentration: Option<ConcentrationDecl>,
    /// Yao 声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yao: Option<YaoDecl>,
}

/// 读数（产物 `atlas.error_budget_randomized/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorBudgetReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 模式回显。
    pub mode: String,
    /// `ready` / `partial` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 来源强度：`proven` / `conjectured` / `sampled`。
    pub cert_kind: String,
    /// 失败概率界 / Yao 下界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
    /// 反解出的所需位数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_bits: Option<u32>,
    /// 短摘要能升级到的最强来源强度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgrade_ceiling: Option<String>,
    /// 用到的定理。
    pub theorem_used: String,
    /// 方案闸：`passed` / `refused` / `not_applicable`。
    pub scheme_gate: String,
    /// 模式相关的细节。
    pub details: Value,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

fn cert_strength(kind: &str) -> Option<u8> {
    match kind {
        "proven" => Some(3),
        "conjectured" => Some(2),
        "sampled" => Some(1),
        _ => None,
    }
}

fn validate_positive_finite(value: f64, name: &str) -> Result<(), ErrorBudgetError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ErrorBudgetError::undetermined(format!(
            "{name}_invalid: 必须是正有限数，收到 {value}"
        )));
    }
    Ok(())
}

/// 通用哈希碰撞预算。
fn evaluate_hash(decl: &HashDecl) -> Result<ErrorBudgetReading, ErrorBudgetError> {
    if !matches!(
        decl.family.as_str(),
        "carter_wegman" | "polynomial" | "multiply_shift"
    ) {
        return Err(ErrorBudgetError::undetermined(format!(
            "hash_family_unknown: 哈希族 `{}` 未登记（carter_wegman / polynomial / multiply_shift）",
            decl.family
        )));
    }
    if decl.bits == 0 {
        return Err(ErrorBudgetError::undetermined(
            "hash_bits_zero: 摘要位数为 0 ⇒ 没有信息",
        ));
    }
    if decl.n_keys < 2 {
        return Err(ErrorBudgetError::undetermined(
            "hash_keys_too_few: 键数 < 2 ⇒ 没有碰撞对",
        ));
    }
    validate_positive_finite(decl.target_error, "target_error")?;
    if decl.target_error >= 1.0 {
        return Err(ErrorBudgetError::undetermined(
            "target_error_not_less_than_one: 目标碰撞概率必须 < 1",
        ));
    }
    if cert_strength(&decl.cert_kind).is_none() {
        return Err(ErrorBudgetError::undetermined(format!(
            "cert_kind_unknown: 来源强度 `{}` 未登记（proven / conjectured / sampled）",
            decl.cert_kind
        )));
    }
    // 通用族：单对碰撞概率 ≤ 2^{-bits}。
    let p_pair = 2.0f64.powi(-(decl.bits as i32));
    let pairs = (decl.n_keys as u64) * (decl.n_keys as u64 - 1) / 2;
    // 数值稳定：1 − (1−p)^m = −expm1(m·ln1p(−p))，避免 p 极小时 1−p 舍入成 1。
    let prob_some_collision = -((pairs as f64) * (-p_pair).ln_1p()).exp_m1();
    let expected_collisions = pairs as f64 * p_pair;
    // 反解：pairs * 2^{-b} ≤ ε ⇒ b ≥ log2(pairs / ε)。
    let required_bits = (pairs as f64 / decl.target_error).log2().ceil() as u32;
    let upgrade_ceiling = if decl.target_error >= p_pair {
        "proven"
    } else {
        "conjectured"
    };
    let mut gaps: Vec<String> = Vec::new();
    let mut status = "ready".to_string();
    if cert_strength(&decl.cert_kind) > cert_strength(upgrade_ceiling) {
        status = "partial".into();
        gaps.push(format!(
            "cert_kind_exceeds_ceiling: 声明来源强度 `{}` 强于短摘要能支撑的 `{}`（{} 位 ⇒ 单对碰撞 ≤ {:.3e}）",
            decl.cert_kind, upgrade_ceiling, decl.bits, p_pair
        ));
    }
    let mut details = json!({
        "family": decl.family,
        "bits": decl.bits,
        "n_keys": decl.n_keys,
        "target_error": decl.target_error,
        "pair_collision_probability": p_pair,
        "pair_count": pairs,
        "prob_some_collision": prob_some_collision,
        "expected_collisions": expected_collisions,
        "required_bits": required_bits,
        "upgrade_ceiling": upgrade_ceiling,
    });
    if let Some(t) = decl.t {
        // 泊松近似（成对独立 ⇒ 碰撞次数近似 Poisson(λ)）；标注为近似。
        let lambda = expected_collisions;
        let mut cumulative = 0.0f64;
        let mut term = (-lambda).exp();
        for k in 0..t {
            if k > 0 {
                term *= lambda / k as f64;
            }
            cumulative += term;
        }
        let prob_at_least_t = 1.0 - cumulative;
        details["prob_at_least_t_collisions"] = json!(prob_at_least_t);
        details["prob_at_least_t_method"] = json!("poisson_approximation");
        gaps.push("prob_at_least_t 是泊松近似（成对独立不足以保证精确二项）".into());
    }
    Ok(ErrorBudgetReading {
        schema: SCHEMA_ERROR_BUDGET.into(),
        mode: MODE_HASH.into(),
        status: status.clone(),
        reason: if status == "partial" {
            Some("声明的来源强度超过短摘要的升级上限".into())
        } else {
            None
        },
        cert_kind: decl.cert_kind.clone(),
        bound: Some(prob_some_collision),
        required_bits: Some(required_bits),
        upgrade_ceiling: Some(upgrade_ceiling.into()),
        theorem_used: match decl.family.as_str() {
            "carter_wegman" => "carter_wegman_universal_hashing",
            "polynomial" => "polynomial_hashing_universal",
            _ => "multiply_shift_universal",
        }
        .into(),
        scheme_gate: "not_applicable".into(),
        details,
        gaps,
        provenance: json!({
            "estimator": "universal_hashing_collision_budget",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
        }),
    })
}

/// 集中不等式。
fn evaluate_concentration(decl: &ConcentrationDecl) -> Result<ErrorBudgetReading, ErrorBudgetError> {
    if decl.n == 0 {
        return Err(ErrorBudgetError::undetermined(
            "n_zero: 样本数为 0 ⇒ 不等式无内容",
        ));
    }
    validate_positive_finite(decl.epsilon, "epsilon")?;
    if decl.scheme.independence != "declared" && decl.scheme.independence != "not_assumed" {
        return Err(ErrorBudgetError::undetermined(format!(
            "independence_unknown: 独立性口径 `{}` 未登记（declared / not_assumed）",
            decl.scheme.independence
        )));
    }
    let needs_independence = matches!(
        decl.inequality.as_str(),
        "hoeffding" | "bernstein" | "bennett"
    );
    if needs_independence && decl.scheme.independence != "declared" {
        return Err(ErrorBudgetError::undetermined(format!(
            "scheme_gate_refuses_{}_without_independence: 未声明独立 ⇒ 拒绝使用需要独立的定理；请声明独立或改用 Markov / Chebyshev / Azuma",
            decl.inequality
        )));
    }
    let n = decl.n as f64;
    let epsilon = decl.epsilon;
    let (bound, theorem) = match decl.inequality.as_str() {
        "hoeffding" => {
            let range = decl
                .scheme
                .per_sample_range
                .ok_or_else(|| ErrorBudgetError::missing("per_sample_range_missing: Hoeffding 需要单样本取值范围"))?;
            validate_positive_finite(range, "per_sample_range")?;
            (
                (-2.0 * n * epsilon * epsilon / (range * range)).exp(),
                "hoeffding",
            )
        }
        "bernstein" => {
            let variance = decl
                .scheme
                .variance
                .ok_or_else(|| ErrorBudgetError::missing("variance_missing: Bernstein 需要方差上界"))?;
            let bound_m = decl
                .scheme
                .bound
                .ok_or_else(|| ErrorBudgetError::missing("bound_missing: Bernstein 需要单样本绝对值上界"))?;
            validate_positive_finite(variance, "variance")?;
            validate_positive_finite(bound_m, "bound")?;
            (
                (-(n * epsilon * epsilon) / (2.0 * variance + (2.0 / 3.0) * bound_m * epsilon)).exp(),
                "bernstein",
            )
        }
        "bennett" => {
            let variance = decl
                .scheme
                .variance
                .ok_or_else(|| ErrorBudgetError::missing("variance_missing: Bennett 需要方差上界"))?;
            let bound_m = decl
                .scheme
                .bound
                .ok_or_else(|| ErrorBudgetError::missing("bound_missing: Bennett 需要单样本绝对值上界"))?;
            validate_positive_finite(variance, "variance")?;
            validate_positive_finite(bound_m, "bound")?;
            let u = bound_m * epsilon / variance;
            let h = (1.0 + u) * (1.0 + u).ln() - u;
            (
                ((-variance / (bound_m * bound_m)) * h).exp(),
                "bennett",
            )
        }
        "azuma" => {
            let difference = decl
                .scheme
                .martingale_difference
                .ok_or_else(|| ErrorBudgetError::missing("martingale_difference_missing: Azuma 需要鞅差上界"))?;
            validate_positive_finite(difference, "martingale_difference")?;
            (
                (-(epsilon * epsilon) / (2.0 * n * difference * difference)).exp(),
                "azuma",
            )
        }
        "markov" => {
            let expectation = decl
                .scheme
                .expectation
                .ok_or_else(|| ErrorBudgetError::missing("expectation_missing: Markov 需要期望"))?;
            if expectation < 0.0 || !expectation.is_finite() {
                return Err(ErrorBudgetError::undetermined(
                    "expectation_invalid: 期望必须是非负有限数",
                ));
            }
            let bound = if epsilon <= expectation {
                1.0
            } else {
                expectation / epsilon
            };
            (bound, "markov")
        }
        "chebyshev" => {
            let variance = decl
                .scheme
                .variance
                .ok_or_else(|| ErrorBudgetError::missing("variance_missing: Chebyshev 需要方差"))?;
            if variance < 0.0 || !variance.is_finite() {
                return Err(ErrorBudgetError::undetermined(
                    "variance_invalid: 方差必须是非负有限数",
                ));
            }
            if decl.scheme.independence == "declared" {
                (variance / (n * epsilon * epsilon), "chebyshev")
            } else {
                // 未声明独立 ⇒ 用最坏情形 Var(mean) ≤ M²（更松，但成立）。
                let bound_m = decl
                    .scheme
                    .bound
                    .ok_or_else(|| ErrorBudgetError::missing(
                        "bound_missing: 未声明独立时 Chebyshev 需要单样本绝对值上界才能给最坏情形方差",
                    ))?;
                validate_positive_finite(bound_m, "bound")?;
                ((bound_m * bound_m) / (epsilon * epsilon), "chebyshev_worst_case")
            }
        }
        other => {
            return Err(ErrorBudgetError::undetermined(format!(
                "inequality_unknown: 不等式 `{other}` 未登记（hoeffding / bernstein / bennett / azuma / markov / chebyshev）"
            )))
        }
    };
    Ok(ErrorBudgetReading {
        schema: SCHEMA_ERROR_BUDGET.into(),
        mode: MODE_CONCENTRATION.into(),
        status: "ready".into(),
        reason: None,
        cert_kind: "proven".into(),
        bound: Some(bound),
        required_bits: None,
        upgrade_ceiling: None,
        theorem_used: theorem.into(),
        scheme_gate: if needs_independence { "passed" } else { "not_applicable" }.into(),
        details: json!({
            "inequality": decl.inequality,
            "n": decl.n,
            "epsilon": decl.epsilon,
            "independence": decl.scheme.independence,
            "bound": bound,
        }),
        gaps: Vec::new(),
        provenance: json!({
            "estimator": "concentration_inequality",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "independence_declared": decl.scheme.independence == "declared",
        }),
    })
}

/// Yao 极小极大。
fn evaluate_yao(decl: &YaoDecl) -> Result<ErrorBudgetReading, ErrorBudgetError> {
    let tolerance = decl
        .tolerance
        .ok_or_else(|| ErrorBudgetError::missing("tolerance_missing: Yao 需要归一 / 检验容差"))?;
    validate_positive_finite(tolerance, "tolerance")?;
    if decl.distribution.len() != decl.min_deterministic_cost.len() {
        return Err(ErrorBudgetError::undetermined(format!(
            "yao_shape: 分布长度 {} 与代价长度 {} 不一致",
            decl.distribution.len(),
            decl.min_deterministic_cost.len()
        )));
    }
    if decl.distribution.is_empty() {
        return Err(ErrorBudgetError::undetermined(
            "yao_empty: 输入分布为空",
        ));
    }
    validate_distribution(&decl.distribution, tolerance)?;
    for (index, value) in decl.min_deterministic_cost.iter().enumerate() {
        if !value.is_finite() || *value < 0.0 {
            return Err(ErrorBudgetError::undetermined(format!(
                "yao_cost_invalid: 第 {index} 个代价必须是非负有限数"
            )));
        }
    }
    let lower_bound: f64 = decl
        .distribution
        .iter()
        .zip(decl.min_deterministic_cost.iter())
        .map(|(p, c)| p * c)
        .sum();
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;
    let mut gaps: Vec<String> = Vec::new();
    if let Some(randomized) = decl.randomized_worst_case {
        if !randomized.is_finite() || randomized < 0.0 {
            return Err(ErrorBudgetError::undetermined(
                "yao_randomized_invalid: 随机算法代价必须是非负有限数",
            ));
        }
        if lower_bound > randomized + tolerance {
            status = "undetermined".into();
            reason = Some(format!(
                "yao_violation: 下界 {lower_bound:.6e} 超过声明的随机算法最坏代价 {randomized:.6e}；\
                 声明分布 / 代价 / 随机算法三者至少有一个不一致",
                lower_bound = lower_bound,
                randomized = randomized
            ));
        } else {
            gaps.push(format!(
                "随机算法最坏代价 {} ≥ Yao 下界 {}（下界成立）",
                randomized, lower_bound
            ));
        }
    }
    Ok(ErrorBudgetReading {
        schema: SCHEMA_ERROR_BUDGET.into(),
        mode: MODE_YAO.into(),
        status,
        reason,
        cert_kind: "proven".into(),
        bound: Some(lower_bound),
        required_bits: None,
        upgrade_ceiling: None,
        theorem_used: "yao_minimax_principle".into(),
        scheme_gate: "not_applicable".into(),
        details: json!({
            "input_count": decl.distribution.len(),
            "lower_bound": lower_bound,
            "randomized_worst_case": decl.randomized_worst_case,
            "tolerance": tolerance,
        }),
        gaps,
        provenance: json!({
            "estimator": "yao_minimax",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
        }),
    })
}

fn validate_distribution(p: &[f64], tolerance: f64) -> Result<(), ErrorBudgetError> {
    let mut sum = 0.0f64;
    for (index, value) in p.iter().enumerate() {
        if !value.is_finite() || *value < 0.0 {
            return Err(ErrorBudgetError::undetermined(format!(
                "distribution_invalid: 第 {index} 项必须是非负有限数"
            )));
        }
        sum += value;
    }
    if (sum - 1.0).abs() > tolerance {
        return Err(ErrorBudgetError::undetermined(format!(
            "distribution_normalization: 分布和偏离 1 达 {:.3e}，超过容差 {:.3e}",
            (sum - 1.0).abs(),
            tolerance
        )));
    }
    Ok(())
}

/// 由请求产出随机化错误预算读数。
pub fn evaluate(request: &ErrorBudgetRequest) -> Result<ErrorBudgetReading, ErrorBudgetError> {
    match request.mode.as_str() {
        MODE_HASH => {
            let decl = request
                .hash
                .as_ref()
                .ok_or_else(|| ErrorBudgetError::missing("hash_missing: mode=hash 需要 hash 声明"))?;
            evaluate_hash(decl)
        }
        MODE_CONCENTRATION => {
            let decl = request.concentration.as_ref().ok_or_else(|| {
                ErrorBudgetError::missing("concentration_missing: mode=concentration 需要 concentration 声明")
            })?;
            evaluate_concentration(decl)
        }
        MODE_YAO => {
            let decl = request
                .yao
                .as_ref()
                .ok_or_else(|| ErrorBudgetError::missing("yao_missing: mode=yao 需要 yao 声明"))?;
            evaluate_yao(decl)
        }
        other => Err(ErrorBudgetError::undetermined(format!(
            "mode_unknown: 模式 `{other}` 未登记（hash / concentration / yao）"
        ))),
    }
}

/// 请求端口的载荷标识。
pub fn error_budget_request_schema() -> &'static str {
    SCHEMA_ERROR_BUDGET_REQUEST
}
