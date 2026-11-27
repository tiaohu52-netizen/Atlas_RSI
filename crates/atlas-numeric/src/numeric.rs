//! 归约误差界、深度记账与位级可重现证书。
//!
//! 数学定义来自 K0 报告（`research/kseries_20261107/K0/`，文献见该报告 §1）：
//! Higham (1993, 2002)、Demmel & Nguyen (2013)、Blanchard–Higham–Mary (2020)。
//! 闭式量同时登记在公式语言里（`formulas/numeric.atlas`）。
//!
//! 本模块只做纯算术，不读任何矩阵 payload。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    NumericError, SCHEMA_NUMERIC_BOUND, SCHEMA_NUMERIC_BOUND_REQUEST,
    SCHEMA_REDUCTION_TOPOLOGY, SCHEMA_REPRO_CERTIFICATE,
};

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, NumericError> {
    atlas_compute::eval_scalar(name, args).map_err(NumericError::from)
}

impl From<atlas_compute::ExecFailure> for NumericError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        NumericError::Undetermined(failure.reason().to_string())
    }
}

/// 单位舍入 `u = 2^-p`（p 是有效位数，含隐式位；round-to-nearest）。
///
/// `p` 是**输入**，不是逐格式常数表：f16 → p=11、f32 → p=24、f64 → p=53 由调用方声明。
///
/// 公式语言的 `pow` 指数必须是数字字面量（变量指数无法折进单位代数），
/// 因此 `2^-p` 如实留在 Rust（`formulas/numeric.atlas` 已登记这条边界），不是影子算式。
pub fn unit_roundoff(p: u32) -> f64 {
    2.0f64.powi(-(p as i32))
}

/// `gamma_k = ku / (1 - ku)`，仅当 `ku < 1` 有定义（Higham 2002, Lemma 3.1）。
/// 数学定义唯一来源是公式 `numeric_gamma`；这里只做定义域判定。
pub fn gamma(k: u64, u: f64) -> Result<f64, NumericError> {
    let ku = k as f64 * u;
    if ku >= 1.0 {
        return Err(NumericError::undetermined(format!(
            "ku_ge_1: k={k}, u={u} ⇒ ku={ku} ≥ 1，gamma_k 无定义（不是误差变大，是界语言失效）"
        )));
    }
    eval_scalar(
        "numeric_gamma",
        &[
            atlas_formula::Value::Scalar(k as f64),
            atlas_formula::Value::Scalar(u),
        ],
    )
}

/// `ceil(log2(n))`（`n >= 1`，用位运算，不走浮点）。
///
/// 公式语言没有 `ceil` / `log2` 内核 ⇒ pairwise/blocked/lane 的深度记账如实留在 Rust。
fn ceil_log2(n: u64) -> u64 {
    64 - (n - 1).leading_zeros() as u64
}

/// 串行归约深度 `k = n - 1`：数学定义唯一来源是公式 `numeric_depth_serial`。
///
/// 产物字段 `depth_k` 是 `u64` 整数记账；公式给的是 scalar，回到整数前如实校验
/// 有限性与范围，不做静默截断。
pub fn sequential_depth(n: u64) -> Result<u64, NumericError> {
    if n == 0 {
        return Err(NumericError::undetermined(
            "invalid_topology: n 必须 ≥ 1（空输入的求和量无定义）",
        ));
    }
    let depth = eval_scalar("numeric_depth_serial", &[atlas_formula::Value::Scalar(n as f64)])?;
    if !depth.is_finite() || depth < 0.0 || depth > u64::MAX as f64 {
        return Err(NumericError::undetermined(format!(
            "depth_out_of_range: 串行深度 {depth} 不在 u64 记账范围"
        )));
    }
    Ok(depth as u64)
}

/// 二叉树（pairwise）归约深度 `k = ceil(log2 n)`。
pub fn pairwise_depth(n: u64) -> Result<u64, NumericError> {
    if n == 0 {
        return Err(NumericError::undetermined(
            "invalid_topology: n 必须 ≥ 1（空输入的求和量无定义）",
        ));
    }
    Ok(ceil_log2(n))
}

/// 分块归约深度 `k = (b - 1) + (ceil(n/b) - 1)`（块内串行 + 块间串行；末块可能短）。
pub fn blocked_depth(n: u64, b: u64) -> Result<u64, NumericError> {
    if n == 0 || b == 0 {
        return Err(NumericError::undetermined(
            "invalid_topology: n 与 b 必须 ≥ 1",
        ));
    }
    let blocks = (n + b - 1) / b;
    Ok((b - 1) + (blocks - 1))
}

/// lane 归约深度 `k = (ceil(n/L) - 1) + ceil(log2 L)`（lane 内串行 + lane 间二叉树）。
pub fn lane_depth(n: u64, lanes: u64) -> Result<u64, NumericError> {
    if n == 0 || lanes == 0 {
        return Err(NumericError::undetermined(
            "invalid_topology: n 与 L 必须 ≥ 1",
        ));
    }
    let per_lane = (n + lanes - 1) / lanes;
    Ok((per_lane - 1) + ceil_log2(lanes))
}

/// 绝对最坏情形求和界 `gamma_k · Σ|x_i|`（Higham 定理 2.1）。
/// 数学定义唯一来源是公式 `numeric_sum_abs_bound`。
///
/// 成立条件 `ku < 1` 与无溢出/下溢是调用方的证书义务；本函数只校验定义域并取公式值。
pub fn summation_abs_bound(k: u64, u: f64, sum_abs: f64) -> Result<f64, NumericError> {
    if !sum_abs.is_finite() {
        return Err(NumericError::undetermined(format!(
            "non_finite: Σ|x| = {sum_abs}（溢出/非有限输入破坏标准模型）"
        )));
    }
    // 复用 gamma 的定义域校验（ku < 1）；界本身由公式单一给出，不在此手写乘法。
    gamma(k, u)?;
    eval_scalar(
        "numeric_sum_abs_bound",
        &[
            atlas_formula::Value::Scalar(k as f64),
            atlas_formula::Value::Scalar(u),
            atlas_formula::Value::Scalar(sum_abs),
        ],
    )
}

/// 求和条件数 `κ = Σ|x_i| / |Σx_i|`（cancellation 指标）。
/// 数学定义唯一来源是公式 `numeric_sum_condition`。
///
/// `Σx_i = 0` 时相对偏差无定义 ⇒ `undetermined(zero_exact_sum)`，不补默认值。
pub fn condition_number_from_sums(sum_abs: f64, abs_sum: f64) -> Result<f64, NumericError> {
    if !sum_abs.is_finite() || !abs_sum.is_finite() {
        return Err(NumericError::undetermined(
            "non_finite: Σ|x| 或 |Σx| 非有限",
        ));
    }
    if abs_sum == 0.0 {
        return Err(NumericError::undetermined(
            "zero_exact_sum: Σx_i = 0 ⇒ 相对量（κ、相对界）无定义",
        ));
    }
    eval_scalar(
        "numeric_sum_condition",
        &[
            atlas_formula::Value::Scalar(sum_abs),
            atlas_formula::Value::Scalar(abs_sum),
        ],
    )
}

/// 结合律破缺度上界 `BAD = (gamma_ka + gamma_kb) · κ`（kernel.md §3，L2 派生量）。
/// 数学定义唯一来源是公式 `numeric_bad_bound`。
pub fn associativity_bound(
    k_a: u64,
    k_b: u64,
    u: f64,
    kappa: f64,
) -> Result<f64, NumericError> {
    if !kappa.is_finite() {
        return Err(NumericError::undetermined(format!(
            "non_finite: κ = {kappa}"
        )));
    }
    // 复用 gamma 的定义域校验（两侧 ku < 1）；BAD 由公式单一给出，不在此手写加法/乘法。
    gamma(k_a, u)?;
    gamma(k_b, u)?;
    eval_scalar(
        "numeric_bad_bound",
        &[
            atlas_formula::Value::Scalar(k_a as f64),
            atlas_formula::Value::Scalar(k_b as f64),
            atlas_formula::Value::Scalar(u),
            atlas_formula::Value::Scalar(kappa),
        ],
    )
}

/// 一条可重现条件（C1..C5）的声明状态；`Unknown` 不被静默当成成立。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConditionState {
    /// 条件成立。
    Holds,
    /// 条件被违反。
    Violated,
    /// 条件未知（缺声明或需执行侧核验）。
    Unknown,
}

/// 一条可重现条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct Condition {
    /// 条件 id（`C1`..`C5`）。
    pub id: String,
    /// 声明状态。
    pub state: ConditionState,
}

/// 证书判定：声明条件的合取。空声明不证明任何事（`undetermined`），不是默认通过。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ReproCertificate {
    /// 固定为 [`crate::SCHEMA_REPRO_CERTIFICATE`]。
    pub schema: String,
    /// 声明条件。
    pub conditions: Vec<Condition>,
    /// `certified` / `not_certified` / `undetermined`。
    pub verdict: String,
    /// 非 certified 时的原因（违反/未知的条件 id）。
    #[serde(default)]
    pub reasons: Vec<String>,
}

/// 由声明条件产出证书判定。
pub fn certificate_verdict(conditions: &[Condition]) -> ReproCertificate {
    if conditions.is_empty() {
        return ReproCertificate {
            schema: SCHEMA_REPRO_CERTIFICATE.into(),
            conditions: Vec::new(),
            verdict: "undetermined".into(),
            reasons: vec!["no_conditions_declared: 空声明不证明任何事".into()],
        };
    }
    let failed: Vec<String> = conditions
        .iter()
        .filter(|c| c.state == ConditionState::Violated)
        .map(|c| c.id.clone())
        .collect();
    if !failed.is_empty() {
        return ReproCertificate {
            schema: SCHEMA_REPRO_CERTIFICATE.into(),
            conditions: conditions.to_vec(),
            verdict: "not_certified".into(),
            reasons: failed,
        };
    }
    let unknown: Vec<String> = conditions
        .iter()
        .filter(|c| c.state == ConditionState::Unknown)
        .map(|c| c.id.clone())
        .collect();
    if !unknown.is_empty() {
        return ReproCertificate {
            schema: SCHEMA_REPRO_CERTIFICATE.into(),
            conditions: conditions.to_vec(),
            verdict: "undetermined".into(),
            reasons: unknown,
        };
    }
    ReproCertificate {
        schema: SCHEMA_REPRO_CERTIFICATE.into(),
        conditions: conditions.to_vec(),
        verdict: "certified".into(),
        reasons: Vec::new(),
    }
}

/// dtype 与算术语义声明（`atlas.numeric_scheme/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct NumericScheme {
    /// 固定为 [`crate::SCHEMA_NUMERIC_SCHEME`]。
    pub schema: String,
    /// 有效位数 `p`（含隐式位）；`u = 2^-p`。
    pub significand_bits: u32,
    /// 舍入模式（`nearest_even` / `toward_zero` / ...）。
    pub rounding: String,
    /// FMA 收缩策略（`on` / `off` / `declared_unknown`）。
    pub fma_contraction: String,
    /// 是否观测到溢出（`null` = 未声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow_observed: Option<bool>,
    /// 下溢/FTZ 语义声明（`null` = 未声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub underflow_ftz: Option<String>,
}

/// 归约拓扑种类（拓扑参数是数据，不是算子分支）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TopologyKind {
    /// 串行。
    Serial,
    /// 二叉树（pairwise）。
    Pairwise,
    /// 分块：块内串行 + 块间串行。
    Blocked {
        /// 块长 `b`。
        block: u64,
    },
    /// lane：lane 内串行 + lane 间二叉树。
    Lane {
        /// lane 数 `L`。
        lanes: u64,
    },
}

/// 归约树声明（输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct TopologyDeclaration {
    /// 元素数 `n`。
    pub n: u64,
    /// 拓扑种类与参数。
    pub kind: TopologyKind,
    /// 叶序摘要（C1 用；`null` = 未声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_order_digest: Option<String>,
}

/// 归约树产物（`atlas.reduction_topology/1`）：声明 + 由公式算出的深度 `k`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ReductionTopology {
    /// 固定为 [`crate::SCHEMA_REDUCTION_TOPOLOGY`]。
    pub schema: String,
    /// 元素数 `n`。
    pub n: u64,
    /// 拓扑种类与参数。
    pub kind: TopologyKind,
    /// 叶序摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_order_digest: Option<String>,
    /// 由公式算出的深度记账 `k`（L2）。
    pub depth_k: u64,
}

/// 归约误差界请求（`atlas.numeric_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct NumericRequest {
    /// 算术方案声明。
    pub scheme: NumericScheme,
    /// 主归约拓扑。
    pub topology: TopologyDeclaration,
    /// 绝对值和 `Σ|x_i|`（调用方显式供给）。
    pub sum_abs: f64,
    /// 精确和的绝对值 `|Σx_i|`（给定时可算 κ 与 BAD）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_sum: Option<f64>,
    /// 第二归约拓扑（给定时可算结合律破缺度上界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_topology: Option<TopologyDeclaration>,
    /// 实测绝对误差（给定时与界对照，产出比值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_abs_error: Option<f64>,
    /// 可重现条件声明（C1..C5）。
    #[serde(default)]
    pub conditions: Vec<Condition>,
}

/// 归约误差界产物（`atlas.numeric_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct NumericBound {
    /// 固定为 [`crate::SCHEMA_NUMERIC_BOUND`]。
    pub schema: String,
    /// 算术方案声明。
    pub scheme: NumericScheme,
    /// 归约拓扑（含深度 `k`）。
    pub topology: ReductionTopology,
    /// `gamma_k`（`ku ≥ 1` 时为 `null`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma_k: Option<f64>,
    /// 绝对界 `gamma_k · Σ|x|`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_bound: Option<f64>,
    /// 求和条件数 `κ`（`Σx = 0` 时为 `null`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_number: Option<f64>,
    /// 结合律破缺度上界 `BAD`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bad_bound: Option<f64>,
    /// 实测误差与界的比值（给定时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_ratio: Option<f64>,
    /// 可重现证书。
    pub certificate: ReproCertificate,
    /// `ready` / `undetermined`（界语言失效时）。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 由请求产出归约误差界与证书；缺输入/条件不成立时产出带原因的三态。
pub fn evaluate_numeric(request: &NumericRequest) -> Result<NumericBound, NumericError> {
    if request.scheme.significand_bits == 0 {
        return Err(NumericError::missing(
            "significand_bits_absent: p=0 不是合法的算术方案声明",
        ));
    }
    let u = unit_roundoff(request.scheme.significand_bits);
    let depth_k = depth_of(&request.topology)?;
    let certificate = certificate_verdict(&request.conditions);

    // 只有串行拓扑的深度是公式量；pairwise/blocked/lane 需要 ceil(log2 n)，如实留在 Rust。
    let mut formula_bindings = json!({
        "gamma_k": "numeric_gamma",
        "abs_bound": "numeric_sum_abs_bound",
        "condition_number": "numeric_sum_condition",
        "bad_bound": "numeric_bad_bound",
        "measured_ratio": "numeric_measured_ratio",
    });
    if matches!(request.topology.kind, TopologyKind::Serial) {
        formula_bindings["topology.depth_k"] = json!("numeric_depth_serial");
    }

    let mut bound = NumericBound {
        schema: SCHEMA_NUMERIC_BOUND.into(),
        scheme: request.scheme.clone(),
        topology: ReductionTopology {
            schema: SCHEMA_REDUCTION_TOPOLOGY.into(),
            n: request.topology.n,
            kind: request.topology.kind.clone(),
            leaf_order_digest: request.topology.leaf_order_digest.clone(),
            depth_k,
        },
        gamma_k: None,
        abs_bound: None,
        condition_number: None,
        bad_bound: None,
        measured_ratio: None,
        certificate,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_NUMERIC_REDUCTION,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": formula_bindings,
            "formulas": [
                "numeric_gamma", "numeric_depth_serial", "numeric_sum_abs_bound",
                "numeric_sum_condition", "numeric_bad_bound", "numeric_measured_ratio",
            ],
            "rust_only": [
                "unit_roundoff: u = 2^-p（pow 指数必须是字面量，公式语言不支持变量指数）",
                "pairwise/blocked/lane depth: 需要 ceil(log2 n)，公式语言无 ceil/log2 内核",
                "certificate_verdict: 声明条件的合取判定，不是数值公式",
            ],
            "inputs": "declared",
            "literature": [
                "Higham (1993), doi:10.1137/0914050",
                "Higham (2002), doi:10.1137/1.9780898718027",
                "Demmel-Nguyen (2013), doi:10.1109/ARITH.2013.9",
            ],
        }),
    };

    // gamma_k / 绝对界：ku ≥ 1 时界语言失效，但深度记账、κ、证书照常保留。
    match gamma(depth_k, u) {
        Ok(g) => {
            bound.gamma_k = Some(g);
            match summation_abs_bound(depth_k, u, request.sum_abs) {
                Ok(b) => bound.abs_bound = Some(b),
                Err(error) => {
                    bound.status = "undetermined".into();
                    bound.reason = Some(error.reason().to_string());
                }
            }
        }
        Err(error) => {
            bound.status = "undetermined".into();
            bound.reason = Some(error.reason().to_string());
        }
    }

    // κ 与 BAD：分槽保留，不因界失效而丢失。
    if let Some(abs_sum) = request.abs_sum {
        match condition_number_from_sums(request.sum_abs, abs_sum) {
            Ok(kappa) => {
                bound.condition_number = Some(kappa);
                if let Some(second) = &request.second_topology {
                    let k_b = depth_of(second)?;
                    match associativity_bound(depth_k, k_b, u, kappa) {
                        Ok(bad) => bound.bad_bound = Some(bad),
                        Err(error) => {
                            if bound.status == "ready" {
                                bound.status = "undetermined".into();
                                bound.reason = Some(error.reason().to_string());
                            }
                        }
                    }
                }
            }
            Err(error) => {
                if bound.status == "ready" {
                    bound.status = "undetermined".into();
                    bound.reason = Some(error.reason().to_string());
                }
            }
        }
    }

    if let (Some(measured), Some(b)) = (request.measured_abs_error, bound.abs_bound) {
        if measured.is_nan() {
            return Err(NumericError::undetermined(
                "non_finite: 实测误差为 NaN".to_string(),
            ));
        }
        bound.measured_ratio = Some(eval_scalar(
            "numeric_measured_ratio",
            &[
                atlas_formula::Value::Scalar(measured),
                atlas_formula::Value::Scalar(b),
            ],
        )?);
    }

    Ok(bound)
}

/// 由拓扑声明算出深度记账 `k`。
fn depth_of(topology: &TopologyDeclaration) -> Result<u64, NumericError> {
    match &topology.kind {
        TopologyKind::Serial => sequential_depth(topology.n),
        TopologyKind::Pairwise => pairwise_depth(topology.n),
        TopologyKind::Blocked { block } => blocked_depth(topology.n, *block),
        TopologyKind::Lane { lanes } => lane_depth(topology.n, *lanes),
    }
}

/// 序列化用的请求 schema 标识（供 adapter 与测试引用）。
pub fn request_schema() -> &'static str {
    SCHEMA_NUMERIC_BOUND_REQUEST
}

#[cfg(test)]
mod tests;
