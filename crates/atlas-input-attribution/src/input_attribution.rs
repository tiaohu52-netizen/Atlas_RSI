//! 输入 / token 归因的算术（X10 裁决接入）。
//!
//! X10 的对象是**一次冻结模型推理的输入**（token / 位置序列）在声明 baseline 与声明读出下
//! 各位置的归因。四个估计量分开命名、分开 identity，禁止合并数值或排名。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的位置坐标、per-position baseline、声明梯度 witness、线性 margin 读出
//! 权重、value function 引用与 coalition 预算。本模块不读 safetensors/GGUF payload，不加载
//! 任何模型，不训练、不改权重，不执行前向/反向，也不实现 Monte Carlo Shapley 采样器。真实
//! L4 梯度 / L3 黑盒读出 / 真实 tokenizer ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 归因不是唯一因果真值：不同估计量对同一输入可给出相反排序（X10 REPORT §6.2）。baseline 是
//! 显式输入，绝不替换为总体均值；occlusion 的 off-manifold 替换不等同于模型干预；saliency 不
//! 满足完备性；exact Shapley 只在声明预算内 exact，超预算 ⇒ `undetermined` 或显式 Monte Carlo。
//! `synthetic_only` 不升级为 `real_evidence`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_INPUT_ATTRIBUTION, SCHEMA_INPUT_ATTRIBUTION_REQUEST};

/// 默认 exact Shapley 的 coalition 预算（`2^20 = 1,048,576` 个 coalition 值）。
///
/// 调用方可以显式声明更小的预算；超过预算的 exact 不被声称，而是 `undetermined`。
pub const DEFAULT_EXACT_SHAPLEY_COALITION_BUDGET: usize = 1 << 20;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum InputAttributionError {
    /// 必需声明字段缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立 / 超预算。
    Undetermined(String),
    /// 需要 L3 黑盒读出 / L4 梯度 / 真实 tokenizer 后端实测。
    NeedsBackend(String),
}

impl InputAttributionError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        InputAttributionError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        InputAttributionError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        InputAttributionError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            InputAttributionError::Missing(reason)
            | InputAttributionError::Undetermined(reason)
            | InputAttributionError::NeedsBackend(reason) => reason,
        }
    }
}

/// 参照：显式 baseline / 空 coalition / 闭式精确值 / 缺失（不补 0）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Reference {
    /// 显式 baseline 读出。
    Baseline(f64),
    /// 空 coalition 读出。
    EmptyCoalition(f64),
    /// 闭式参照（如 IG 完备性残差 `v(x)-v(baseline)`）。
    ClosedForm(f64),
    /// 声明梯度 witness（L4 梯度面的实测读数；字符串是其身份描述）。
    DeclaredWitness(String),
    /// 参照不可算 / 未声明。
    Missing,
}

/// 不确定度：精确 / Monte Carlo CI / 未确定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Uncertainty {
    /// 给定声明输入后算术精确。
    Exact,
    /// Monte Carlo CI（`lo` / `hi` / `draws`）。
    MonteCarloCi {
        /// 下界。
        lo: f64,
        /// 上界。
        hi: f64,
        /// 抽样次数。
        draws: usize,
    },
    /// 缺界 / 未确定。
    Undetermined,
}

/// 读数状态。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Status {
    /// 四元组前提齐。
    Ready,
    /// 事实缺失。
    Missing,
    /// 数学不可识别 / 缺界 / 超预算。
    Undetermined,
    /// estimator / scope / condition / unit 不可比。
    Incomparable,
    /// 需要后端；携带缺什么 / 到哪 / 已算。
    NeedsBackend {
        /// 缺什么。
        missing: String,
        /// 补齐后能到哪。
        would_reach: String,
        /// 已经算出什么。
        already_computed: String,
    },
}

/// 读数载荷。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Payload {
    /// 标量。
    Scalar(f64),
    /// 向量（每位置一个归因分数）。
    Vector(Vec<f64>),
}

/// 读数（产物 `atlas.input_attribution/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputAttributionReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 读数名称（`saliency` / `integrated_gradients` / `occlusion` / `shapley`）。
    pub quantity: String,
    /// 归因分数；缺失为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Payload>,
    /// 参照（baseline / 空 coalition / 闭式 / 缺失）。
    pub reference: Reference,
    /// 不确定度。
    pub uncertainty: Uncertainty,
    /// 输入来源、estimator identity 与诚实边界声明。
    pub provenance: Value,
    /// 状态。
    pub status: Status,
    /// 单位（与声明的读出 unit 一致；缺省 `attribution_score`）。
    pub unit: String,
}

/// 归因请求的来源声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputAttributionProvenance {
    /// 来源：`external_executor` / `synthetic_sim`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// 随机种子。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 是否仅合成（不得升级为 `real_evidence`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_only: Option<bool>,
}

/// 请求（输入端口 `atlas.input_attribution_request/1`）。
///
/// 一份请求承载四个 operation 的全部声明字段；每个 operation 只消费自己需要的字段，缺失时
/// 返回 `Missing`，不补默认值。baseline / steps / coalition 预算 / 读出 unit 都是显式输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputAttributionRequest {
    /// 模型引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// 声明的 tokenization / 位置粒度（如 `bpe:cl100k_base`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenization: Option<String>,
    /// 输入位置序列，每个位置是 d 维坐标。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Vec<Vec<f64>>>,
    /// 显式 per-position baseline（绝不用总体均值替换）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<Vec<Vec<f64>>>,
    /// 读出种类（如 `linear_margin` / `declared_witness`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_kind: Option<String>,
    /// 读出目标（如类别 index）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_target: Option<String>,
    /// 读出 witness 引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_witness_ref: Option<String>,
    /// 单位（logit / probability / other；严格相等，不混）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 线性 margin 读出权重（每位置 d 维）；occlusion / Shapley / IG 的 value function。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_weights: Option<Vec<Vec<f64>>>,
    /// 声明的 per-position 梯度 witness（saliency / IG）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradients: Option<Vec<Vec<f64>>>,
    /// 梯度方法声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_method: Option<String>,
    /// IG 步数（显式输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
    /// value function 引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_function_ref: Option<String>,
    /// coalition 规则。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_rule: Option<String>,
    /// 空 coalition 值（加性常数，缺省 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_value: Option<f64>,
    /// Shapley 模式：`exact` / `monte_carlo`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shapley_mode: Option<String>,
    /// exact Shapley 的 coalition 预算（缺省 [`DEFAULT_EXACT_SHAPLEY_COALITION_BUDGET`]）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_budget: Option<usize>,
    /// Monte Carlo draws（仅声明；本 crate 不实现 MC）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<usize>,
    /// 随机种子。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 是否有梯度 witness（显式后端声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_gradients: Option<bool>,
    /// 是否有 value witness（显式后端声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_value_witness: Option<bool>,
    /// 来源声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<InputAttributionProvenance>,
}

fn finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

fn valid_rows(rows: &[Vec<f64>]) -> Option<usize> {
    let d = rows.first()?.len();
    if d == 0 || rows.iter().any(|r| r.len() != d || !finite(r)) {
        return None;
    }
    Some(d)
}

/// L2 norm of each position's gradient vector. A high norm is local sensitivity,
/// not an axiomatically complete contribution.
pub fn saliency(position_gradients: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    if valid_rows(position_gradients).is_none() {
        return Err("saliency: malformed gradients".into());
    }
    Ok(position_gradients
        .iter()
        .map(|r| r.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect())
}

/// Integrated gradients along the straight path baseline -> actual.
/// `grad` returns d-dimensional derivatives for every position.
pub fn integrated_gradients<F>(
    actual: &[Vec<f64>],
    baseline: &[Vec<f64>],
    steps: usize,
    grad: F,
) -> Result<Vec<f64>, String>
where
    F: Fn(&[Vec<f64>]) -> Vec<Vec<f64>>,
{
    let d = valid_rows(actual).ok_or("IG: malformed actual")?;
    if valid_rows(baseline) != Some(d) || actual.len() != baseline.len() || steps == 0 {
        return Err("IG: shape/steps mismatch".into());
    }
    let n = actual.len();
    let delta: Vec<Vec<f64>> = actual
        .iter()
        .zip(baseline)
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
        .collect();
    let mut acc = vec![vec![0.0; d]; n];
    for s in 1..=steps {
        let alpha = s as f64 / steps as f64;
        let point: Vec<Vec<f64>> = baseline
            .iter()
            .zip(&delta)
            .map(|(b, dlt)| b.iter().zip(dlt).map(|(x, y)| x + alpha * y).collect())
            .collect();
        let g = grad(&point);
        if g.len() != n || g.iter().any(|r| r.len() != d || !finite(r)) {
            return Err("IG: malformed gradient".into());
        }
        for i in 0..n {
            for j in 0..d {
                acc[i][j] += g[i][j];
            }
        }
    }
    let out: Vec<f64> = (0..n)
        .map(|i| (0..d).map(|j| delta[i][j] * acc[i][j] / steps as f64).sum())
        .collect();
    if finite(&out) {
        Ok(out)
    } else {
        Err("IG: overflow".into())
    }
}

/// Gradient × Input（单点声明梯度 × 输入差）：消费 L4 梯度面产出的**实测梯度
/// witness**（每位置 d 维向量，在声明位置评估），与输入差逐维相乘后求和。
///
/// 估计量身份与多步 IG 分开：本读数是**单点**声明梯度的 honest 形态
/// （梯度 × 输入），不冒充路径积分 IG；路径积分 IG 需要逐步梯度 witness，
/// 只有余弦/线性读出闭式时仍走既有 `integrated_gradients` 线性路径。
pub fn gradient_x_input(
    actual: &[Vec<f64>],
    baseline: &[Vec<f64>],
    gradients: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    let d = valid_rows(actual).ok_or("gradient_x_input: malformed actual")?;
    if valid_rows(baseline) != Some(d) || valid_rows(gradients) != Some(d) {
        return Err("gradient_x_input: malformed baseline/gradients".into());
    }
    let n = actual.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut sum = 0.0f64;
        for j in 0..d {
            let delta = actual[i][j] - baseline[i][j];
            sum += delta * gradients[i][j];
        }
        if !sum.is_finite() {
            return Err("gradient_x_input: overflow".into());
        }
        out.push(sum);
    }
    Ok(out)
}

/// Replace one position by its baseline and report value(actual)-value(ablated).
/// `value` is an external readout; this is not a structural intervention by itself.
pub fn occlusion<F>(actual: &[Vec<f64>], baseline: &[Vec<f64>], value: F) -> Result<Vec<f64>, String>
where
    F: Fn(&[Vec<f64>]) -> f64,
{
    let d = valid_rows(actual).ok_or("occlusion: malformed actual")?;
    if valid_rows(baseline) != Some(d) || actual.len() != baseline.len() {
        return Err("occlusion: shape mismatch".into());
    }
    let full = value(actual);
    let mut out = Vec::with_capacity(actual.len());
    for i in 0..actual.len() {
        let mut masked = actual.to_vec();
        masked[i] = baseline[i].clone();
        let v = value(&masked);
        if !full.is_finite() || !v.is_finite() {
            return Err("occlusion: non-finite readout".into());
        }
        out.push(full - v);
    }
    Ok(out)
}

/// Exact Shapley by enumerating 2^n coalitions. `value` maps a retained mask to a scalar.
/// Use only when the caller has declared/budgeted 2^n evaluations; otherwise a
/// Monte-Carlo estimator belongs to the same operation with a declared draw count.
pub fn exact_shapley<F>(n: usize, value: F) -> Result<Vec<f64>, String>
where
    F: Fn(&[bool]) -> f64,
{
    if n == 0 || n >= usize::BITS as usize {
        return Err("Shapley: invalid coalition size".into());
    }
    let total = 1usize << n;
    let mut vals = vec![0.0; total];
    for (mask, slot) in vals.iter_mut().enumerate() {
        let mut keep = vec![false; n];
        for i in 0..n {
            keep[i] = (mask >> i) & 1 == 1;
        }
        *slot = value(&keep);
        if !slot.is_finite() {
            return Err("Shapley: non-finite value".into());
        }
    }
    let fact: Vec<f64> = (0..=n)
        .map(|i| (1..=i).map(|x| x as f64).product::<f64>().max(1.0))
        .collect();
    let mut phi = vec![0.0; n];
    for i in 0..n {
        for mask in 0..total {
            if (mask >> i) & 1 == 1 {
                continue;
            }
            let s = mask.count_ones() as usize;
            let coef = fact[s] * fact[n - s - 1] / fact[n];
            phi[i] += coef * (vals[mask | (1 << i)] - vals[mask]);
        }
    }
    if finite(&phi) {
        Ok(phi)
    } else {
        Err("Shapley: overflow".into())
    }
}

/// Shapley efficiency residual `Σφ_i - (v(N) - v(∅))`.
///
/// This is an allocation identity of the declared value function, not a causal effect
/// identity. It is zero for exact Shapley up to floating-point rounding.
pub fn shapley_efficiency(phi: &[f64], v_all: f64, v_empty: f64) -> Result<f64, String> {
    if phi.is_empty() || !finite(phi) || !v_all.is_finite() || !v_empty.is_finite() {
        return Err("Shapley efficiency: malformed input".into());
    }
    Ok(phi.iter().sum::<f64>() - (v_all - v_empty))
}

/// Top-k position indices by descending score. Ties keep the input order's relative
/// ordering only through the sort; a tie is not a trustworthy ranking.
pub fn top_k(scores: &[f64], k: usize) -> Result<Vec<usize>, String> {
    if k == 0 || k > scores.len() || !finite(scores) {
        return Err("top_k: invalid scores/k".into());
    }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap());
    idx.truncate(k);
    Ok(idx)
}

/// Honest status for the four-estimator skeleton: missing declared evidence is a
/// backend need, not a zero; a missing value witness leaves only the gradient side.
pub fn attribution_status(has_inputs: bool, has_baseline: bool, has_value_witness: bool) -> Status {
    if !has_inputs || !has_baseline {
        return Status::NeedsBackend {
            missing: "declared input, per-position baseline, and model readout".into(),
            would_reach: "saliency/IG/occlusion/exact Shapley".into(),
            already_computed: "contract and pure-arithmetic helpers".into(),
        };
    }
    if !has_value_witness {
        return Status::NeedsBackend {
            missing: "declared readout witness for occlusion/Shapley".into(),
            would_reach: "behavioral attribution values".into(),
            already_computed: "gradient-side saliency/IG skeleton".into(),
        };
    }
    Status::Ready
}

fn require<'a, T>(field: &'a Option<T>, name: &str) -> Result<&'a T, InputAttributionError> {
    field.as_ref().ok_or_else(|| {
        InputAttributionError::missing(format!("{name}_missing: 声明字段 {name} 未供给"))
    })
}

fn validate_margin_weights(
    positions: &[Vec<f64>],
    weights: &[Vec<f64>],
) -> Result<(), InputAttributionError> {
    if weights.len() != positions.len()
        || weights
            .iter()
            .zip(positions)
            .any(|(w, x)| w.len() != x.len() || !finite(w))
    || !positions.iter().all(|x| finite(x))
    {
        return Err(InputAttributionError::undetermined(
            "margin_weights_shape_mismatch: margin_weights 必须与 input 同形且有限",
        ));
    }
    Ok(())
}

/// Linear margin readout `v(x) = Σ_i w_i · x_i` over retained positions.
fn margin_value(x: &[Vec<f64>], weights: &[Vec<f64>]) -> f64 {
    x.iter()
        .zip(weights)
        .map(|(xi, wi)| xi.iter().zip(wi).map(|(a, b)| a * b).sum::<f64>())
        .sum()
}

fn provenance_of(request: &InputAttributionRequest, estimator: &str, note: &str) -> Value {
    let declared = request.provenance.as_ref();
    json!({
        "estimator": estimator,
        "source": declared.and_then(|p| p.source.clone()).unwrap_or_else(|| "declared_inputs".into()),
        "seed": declared.and_then(|p| p.seed),
        "synthetic_only": declared.and_then(|p| p.synthetic_only).unwrap_or(true),
        "zero_model": true,
        "tokenization": request.tokenization.clone(),
        "baseline_declared": request.baseline.is_some(),
        "unit": request.unit.clone(),
        "cross_estimator_rank_note": "saliency / integrated_gradients / occlusion / shapley are distinct estimators; their position rankings may disagree; no estimator is the unique causal truth",
        "note": note,
    })
}

fn reading(
    quantity: &str,
    value: Payload,
    reference: Reference,
    uncertainty: Uncertainty,
    request: &InputAttributionRequest,
    estimator: &str,
    note: &str,
) -> InputAttributionReading {
    InputAttributionReading {
        schema: SCHEMA_INPUT_ATTRIBUTION.into(),
        quantity: quantity.into(),
        value: Some(value),
        reference,
        uncertainty,
        provenance: provenance_of(request, estimator, note),
        status: Status::Ready,
        unit: request
            .unit
            .clone()
            .unwrap_or_else(|| "attribution_score".into()),
    }
}

/// 由请求产出 `input_attribution.saliency` 读数。
pub fn evaluate_saliency(
    request: &InputAttributionRequest,
) -> Result<InputAttributionReading, InputAttributionError> {
    if request.has_gradients == Some(false) {
        return Err(InputAttributionError::needs_backend(
            "gradient_witness_absent: 没有声明的 L4 per-position 梯度 witness；saliency 需要它",
        ));
    }
    let gradients = require(&request.gradients, "gradients")?;
    let scores = saliency(gradients).map_err(|reason| {
        InputAttributionError::undetermined(format!("saliency_undefined: {reason}"))
    })?;
    Ok(reading(
        "saliency",
        Payload::Vector(scores),
        Reference::Missing,
        Uncertainty::Exact,
        request,
        "saliency_l2_gradient_norm",
        "s_i = ||d y / d x_i||_2; local sensitivity, not complete or causal; baseline does not participate",
    ))
}

/// 由请求产出 `input_attribution.integrated_gradients` 读数（线性 margin 读出）。
pub fn evaluate_integrated_gradients(
    request: &InputAttributionRequest,
) -> Result<InputAttributionReading, InputAttributionError> {
    if request.has_gradients == Some(false) {
        return Err(InputAttributionError::needs_backend(
            "gradient_witness_absent: 没有声明的 L4 梯度 witness；IG 需要它",
        ));
    }
    let input = require(&request.input, "input")?;
    let baseline = require(&request.baseline, "baseline")?;
    let steps = require(&request.steps, "steps")?;
    // L4 梯度 witness 在场 ⇒ 走 gradient_x_input（单点声明梯度 × 输入差），
    // 不再退化为常数梯度闭包；梯度 witness 的出处（digest / 证据路径）由调用方
    // 经 provenance 声明，synthetic_only 跟随声明而不是硬编码。
    if let Some(gradients) = &request.gradients {
        let attributions = gradient_x_input(input, baseline, gradients).map_err(|reason| {
            InputAttributionError::undetermined(format!("gradient_x_input_undefined: {reason}"))
        })?;
        let grad_norm_total: f64 = gradients
            .iter()
            .flat_map(|row| row.iter())
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt();
        return Ok(reading(
            "gradient_x_input",
            Payload::Vector(attributions),
            Reference::DeclaredWitness(format!(
                "L4 gradient witness, ||g||_2={grad_norm_total:.6e}"
            )),
            Uncertainty::Exact,
            request,
            "gradient_x_input_single_point",
            "单点声明梯度 × 输入差；与多步 IG 是不同估计量身份（估计量不合并）",
        ));
    }
    let weights = require(&request.margin_weights, "margin_weights")?;
    validate_margin_weights(input, weights)?;
    let ig = integrated_gradients(input, baseline, *steps, |_| weights.clone()).map_err(
        |reason| InputAttributionError::undetermined(format!("integrated_gradients_undefined: {reason}")),
    )?;
    let completeness = margin_value(input, weights) - margin_value(baseline, weights);
    if !completeness.is_finite() {
        return Err(InputAttributionError::undetermined(
            "ig_completeness_overflow: 完备性参照非有限",
        ));
    }
    Ok(reading(
        "integrated_gradients",
        Payload::Vector(ig),
        Reference::ClosedForm(completeness),
        Uncertainty::Exact,
        request,
        "integrated_gradients_linear_readout",
        "IG_i = (x_i-b_i) * mean_s grad_i; completeness sum(IG)=v(x)-v(baseline) exact for the declared constant-gradient/linear-margin witness",
    ))
}

/// 由请求产出 `input_attribution.occlusion` 读数（线性 margin 读出）。
pub fn evaluate_occlusion(
    request: &InputAttributionRequest,
) -> Result<InputAttributionReading, InputAttributionError> {
    if request.has_value_witness == Some(false) {
        return Err(InputAttributionError::needs_backend(
            "readout_witness_absent: 没有声明的可求值读出 witness；occlusion 需要它",
        ));
    }
    let input = require(&request.input, "input")?;
    let baseline = require(&request.baseline, "baseline")?;
    let weights = require(&request.margin_weights, "margin_weights")?;
    validate_margin_weights(input, weights)?;
    let occ = occlusion(input, baseline, |x| margin_value(x, weights)).map_err(|reason| {
        InputAttributionError::undetermined(format!("occlusion_undefined: {reason}"))
    })?;
    let v_baseline = margin_value(baseline, weights);
    Ok(reading(
        "occlusion",
        Payload::Vector(occ),
        Reference::Baseline(v_baseline),
        Uncertainty::Exact,
        request,
        "occlusion_single_position_replacement",
        "occ_i = v(x) - v(x with x_i <- b_i); off-manifold single-position replacement, not a structural do-intervention",
    ))
}

/// 由请求产出 `input_attribution.shapley` 读数（exact，线性 margin value function）。
pub fn evaluate_shapley(
    request: &InputAttributionRequest,
) -> Result<InputAttributionReading, InputAttributionError> {
    if request.has_value_witness == Some(false) {
        return Err(InputAttributionError::needs_backend(
            "readout_witness_absent: 没有声明的 value function witness；exact Shapley 需要它",
        ));
    }
    let input = require(&request.input, "input")?;
    let weights = require(&request.margin_weights, "margin_weights")?;
    validate_margin_weights(input, weights)?;
    let empty_value = request.empty_value.unwrap_or(0.0);
    if !empty_value.is_finite() {
        return Err(InputAttributionError::undetermined(
            "empty_value_non_finite: 空 coalition 值必须有限",
        ));
    }
    let mode = request
        .shapley_mode
        .clone()
        .unwrap_or_else(|| "exact".into());
    if mode == "monte_carlo" {
        return Err(InputAttributionError::undetermined(
            "monte_carlo_shapley_not_implemented: 本 crate 只实现 exact；Monte Carlo 需要显式 draws/seed 与 CI witness，不得冒充 exact",
        ));
    }
    if mode != "exact" {
        return Err(InputAttributionError::undetermined(format!(
            "unknown_shapley_mode: {mode} 未登记（只有 exact / monte_carlo）"
        )));
    }
    let n = input.len();
    let budget = request
        .coalition_budget
        .unwrap_or(DEFAULT_EXACT_SHAPLEY_COALITION_BUDGET);
    let required = 1usize.checked_shl(n as u32).unwrap_or(usize::MAX);
    if required > budget {
        return Err(InputAttributionError::undetermined(format!(
            "exact_shapley_budget_exceeded: n={n} 需要 {required} 个 coalition 值，超过声明预算 {budget}；请显式声明 monte_carlo + draws/seed 或提高预算，exact 不被声称"
        )));
    }
    let value = |keep: &[bool]| -> f64 {
        let retained: f64 = keep
            .iter()
            .zip(input.iter())
            .zip(weights.iter())
            .filter(|((k, _), _)| **k)
            .map(|((_, xi), wi)| xi.iter().zip(wi).map(|(a, b)| a * b).sum::<f64>())
            .sum();
        empty_value + retained
    };
    let phi = exact_shapley(n, &value)
        .map_err(|reason| InputAttributionError::undetermined(format!("shapley_undefined: {reason}")))?;
    let v_all = value(&vec![true; n]);
    let v_empty = value(&vec![false; n]);
    let efficiency = shapley_efficiency(&phi, v_all, v_empty)
        .map_err(|reason| InputAttributionError::undetermined(format!("shapley_efficiency_undefined: {reason}")))?;
    if !efficiency.abs().is_finite() {
        return Err(InputAttributionError::undetermined(
            "shapley_efficiency_non_finite: 效率残差非有限",
        ));
    }
    Ok(reading(
        "shapley",
        Payload::Vector(phi),
        Reference::EmptyCoalition(v_empty),
        Uncertainty::Exact,
        request,
        "exact_shapley_linear_value_function",
        "phi_i by exact 2^n enumeration over the declared linear value function; efficiency residual is an allocation identity, not a causal effect",
    ))
}

/// 由操作名与请求产出读数（四个 operation 的分发入口）。
pub fn evaluate_input_attribution(
    operation: &str,
    request: &InputAttributionRequest,
) -> Result<InputAttributionReading, InputAttributionError> {
    match operation {
        "input_attribution.saliency" => evaluate_saliency(request),
        "input_attribution.integrated_gradients" => evaluate_integrated_gradients(request),
        "input_attribution.occlusion" => evaluate_occlusion(request),
        "input_attribution.shapley" => evaluate_shapley(request),
        other => Err(InputAttributionError::undetermined(format!(
            "unknown_operation: {other} 未登记"
        ))),
    }
}

/// 请求端口的载荷标识。
pub fn input_attribution_request_schema() -> &'static str {
    SCHEMA_INPUT_ATTRIBUTION_REQUEST
}
