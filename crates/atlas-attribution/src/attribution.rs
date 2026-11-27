//! 知识定位与影响函数的算术（X5 裁决接入）。
//!
//! X5 的对象是同一个冻结模型对「训练语料重加权」与「事实查询」的自身反应：
//! Estimand A 是训练样本重加权的局部影响 `I_up`（L4 梯度面）；Estimand B 是归因分数
//! （积分梯度）与因果消融效应的定位核验（L2 激活面 + L4 梯度）。两个 estimand 分开命名、
//! 分开 identity，禁止合并数值。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的梯度、Hessian、激活、baseline、消融效应与阈值。本模块不读
//! safetensors/GGUF payload，不加载任何模型，不训练、不微调、不更新参数，也不实现
//! EK-FAC / 大规模 HVP 后端。真实 L2 激活 / L4 梯度 / L2 消融 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `I_up` 是训练样本权重 ε 的**一阶局部反事实导数**，不是精确删除效应；精确删除对照
//! 需要 exact leave-one-out refit（或 ridge 闭式），本模块**不计算**。H 奇异且未 damping
//! ⇒ `undetermined`（不补 0）；H 不定 ⇒ 自影响符号不保证。归因分数不是因果效应；冗余 /
//! 分布式通道下不宣称唯一知识位置。IG 的 baseline 与步数是显式输入，缺失 ⇒ `missing`，
//! 绝不替换为总体均值。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ATTRIBUTION, SCHEMA_ATTRIBUTION_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AttributionError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2 激活 / L4 梯度 / L2 消融后端实测。
    NeedsBackend(String),
}

impl AttributionError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        AttributionError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AttributionError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AttributionError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            AttributionError::Missing(reason)
            | AttributionError::Undetermined(reason)
            | AttributionError::NeedsBackend(reason) => reason,
        }
    }
}

/// 参照：闭式精确值或缺失（缺失不补 0）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Reference {
    /// 闭式参照值。
    ClosedForm(f64),
    /// 参照不可算（如精确 LOO 需要重训）。
    Missing,
}

/// 不确定度：精确 / 携带 CG 残差 / 未确定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Uncertainty {
    /// 算术精确（给定输入）。
    Exact,
    /// 携带 CG 残差 `‖(H+λI)s − g‖`。
    CgResidual(f64),
    /// 缺界（残差 / 谱隙 / CI 未声明）⇒ 未确定。
    Undetermined,
}

/// 读数状态。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Status {
    /// 四元组前提齐。
    Ready,
    /// 事实缺失。
    Missing,
    /// 数学不可识别 / 缺界 / 非驻点。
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
    /// 向量。
    Vector(Vec<f64>),
    /// 定位裁决（`supported` / `redundant_or_distributed` / `undetermined`）。
    Verdict(String),
}

/// L3 定位裁决。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum LocalizationVerdict {
    /// 归因 top-k 与消融证据一致。
    Supported,
    /// 归因高但单消融不足、联合消融才有效（唯一位置不可识别）。
    RedundantOrDistributed,
    /// 缺参照 / 缺界 / 零 margin。
    Undetermined,
}

/// 读数（产物 `atlas.attribution/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributionReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 读数名称（`influence_up` / `self_influence_up` / `integrated_gradients` /
    /// `localization_verdict`）。
    pub quantity: String,
    /// 数值 / 向量 / 裁决；缺失为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Payload>,
    /// 参照（闭式或缺失）。
    pub reference: Reference,
    /// 不确定度。
    pub uncertainty: Uncertainty,
    /// 输入来源与级别。
    pub provenance: Value,
    /// 状态。
    pub status: Status,
    /// 单位。
    pub unit: String,
}

/// 归因请求的来源声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributionProvenance {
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

/// 请求（输入端口 `atlas.attribution_request/1`）。
///
/// 一份请求承载四个 operation 的全部声明字段；每个 operation 只消费自己需要的字段，
/// 缺失时返回 `Missing`，不补默认值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributionRequest {
    /// 模型引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// checkpoint 引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_ref: Option<String>,
    /// 训练样本梯度 `g_train`（`attribution.influence`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g_train: Option<Vec<f64>>,
    /// 测试样本梯度 `g_test`（`attribution.influence`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g_test: Option<Vec<f64>>,
    /// 同一段梯度（`attribution.self_influence`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g: Option<Vec<f64>>,
    /// 平均 Hessian `H`（精确小系统）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian: Option<Vec<Vec<f64>>>,
    /// damping `λ`（声明输入，不是核心常量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping: Option<f64>,
    /// 站点激活 `h`（`attribution.integrated_gradients`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<Vec<f64>>,
    /// IG baseline `h'`（显式输入，绝不用总体均值替换）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<Vec<f64>>,
    /// IG 步数 `S`（显式输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
    /// 线性 margin 读出权重 `w`（`m = w·h`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_weights: Option<Vec<f64>>,
    /// 归因 top-k 单位（`attribution.localize`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_attr_units: Option<Vec<usize>>,
    /// 单通道消融效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_effects: Option<Vec<f64>>,
    /// 联合消融效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_effect: Option<f64>,
    /// 未消融 margin `m0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m0: Option<f64>,
    /// 必要性阈值分数（显式输入，不是核心常量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub necessity_frac: Option<f64>,
    /// 是否有 L2 激活（`attribution.localize`；缺省视为已供给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_activations: Option<bool>,
    /// 是否有 L4 梯度（`attribution.localize`；缺省视为已供给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_gradients: Option<bool>,
    /// 是否有 L2 消融执行器（`attribution.localize`；缺省视为已供给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_ablation: Option<bool>,
    /// 来源声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<AttributionProvenance>,
}

fn finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

fn dot(a: &[f64], b: &[f64]) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err("dot: malformed vectors".into());
    }
    if !finite(a) || !finite(b) {
        return Err("dot: non-finite input".into());
    }
    let v = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    if v.is_finite() {
        Ok(v)
    } else {
        Err("dot: overflow".into())
    }
}

/// Solve (H + damping I) s = b by pivoted Gaussian elimination.
pub fn solve_damped(h: &[Vec<f64>], b: &[f64], damping: f64) -> Result<Vec<f64>, String> {
    let n = b.len();
    if n == 0 || h.len() != n || h.iter().any(|r| r.len() != n) {
        return Err("solve: matrix/vector shape mismatch".into());
    }
    if !damping.is_finite() || damping < 0.0 {
        return Err("solve: damping must be finite and nonnegative".into());
    }
    if !finite(b) {
        return Err("solve: non-finite rhs".into());
    }
    let mut m: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        if !finite(&h[i]) {
            return Err("solve: non-finite matrix".into());
        }
        let mut row = h[i].clone();
        row[i] += damping;
        row.push(b[i]);
        m.push(row);
    }
    for c in 0..n {
        let piv = (c..n)
            .max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())
            .unwrap();
        if m[piv][c] == 0.0 {
            return Err("solve: singular (damping may be required)".into());
        }
        m.swap(c, piv);
        for i in (c + 1)..n {
            let f = m[i][c] / m[c][c];
            for k in c..=n {
                m[i][k] -= f * m[c][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let rhs: f64 = m[i][i + 1..n]
            .iter()
            .zip(&x[i + 1..])
            .map(|(a, b)| a * b)
            .sum();
        x[i] = (m[i][n] - rhs) / m[i][i];
    }
    if finite(&x) {
        Ok(x)
    } else {
        Err("solve: non-finite solution".into())
    }
}

/// I_up(train,test) = -g_test^T (H + damping I)^-1 g_train.
/// Negative means upweighting the training point lowers test loss.
pub fn influence_from_terms(
    g_test: &[f64],
    g_train: &[f64],
    hessian: &[Vec<f64>],
    damping: f64,
) -> Result<f64, String> {
    if g_test.len() != g_train.len() {
        return Err("influence: gradient dimensions differ".into());
    }
    let s = solve_damped(hessian, g_train, damping)?;
    let v = -dot(g_test, &s)?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err("influence: overflow".into())
    }
}

/// Self-influence is the same estimand with g_test = g_train.
pub fn self_influence_from_terms(
    g: &[f64],
    hessian: &[Vec<f64>],
    damping: f64,
) -> Result<f64, String> {
    influence_from_terms(g, g, hessian, damping)
}

/// Right-Riemann integrated gradients: (h-h') * mean_s grad(h' + s/S (h-h')).
/// The baseline and step count are explicit inputs, never defaults.
pub fn integrated_gradients<F>(
    h: &[f64],
    baseline: &[f64],
    steps: usize,
    grad: F,
) -> Result<Vec<f64>, String>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    if h.is_empty() || h.len() != baseline.len() || steps == 0 {
        return Err("IG: malformed dimensions or zero steps".into());
    }
    if !finite(h) || !finite(baseline) {
        return Err("IG: non-finite point".into());
    }
    let delta: Vec<f64> = h.iter().zip(baseline).map(|(x, b)| x - b).collect();
    let mut acc = vec![0.0; h.len()];
    for s in 1..=steps {
        let alpha = s as f64 / steps as f64;
        let point: Vec<f64> = baseline
            .iter()
            .zip(&delta)
            .map(|(b, d)| b + alpha * d)
            .collect();
        let g = grad(&point);
        if g.len() != h.len() || !finite(&g) {
            return Err("IG: malformed/non-finite gradient".into());
        }
        for (a, x) in acc.iter_mut().zip(g) {
            *a += x;
        }
    }
    let out: Vec<f64> = delta
        .iter()
        .zip(acc)
        .map(|(d, a)| d * a / steps as f64)
        .collect();
    if finite(&out) {
        Ok(out)
    } else {
        Err("IG: overflow".into())
    }
}

/// 线性 margin 读出 `m = w·h`。
pub fn linear_margin(h: &[f64], w: &[f64]) -> Result<f64, String> {
    dot(h, w)
}

/// 把单位 `unit` 置零。
pub fn ablate(h: &[f64], unit: usize) -> Result<Vec<f64>, String> {
    if unit >= h.len() {
        return Err("ablate: unit out of range".into());
    }
    let mut out = h.to_vec();
    out[unit] = 0.0;
    Ok(out)
}

/// margin(h with h_j <- 0) - margin(h), a distinct causal-ablation estimator.
pub fn ablation_effect(h: &[f64], w: &[f64], unit: usize) -> Result<f64, String> {
    let m0 = linear_margin(h, w)?;
    let m1 = linear_margin(&ablate(h, unit)?, w)?;
    Ok(m1 - m0)
}

/// L3 localization verdict with `necessity_frac` supplied by the caller.
pub fn localize(
    top_attr_units: &[usize],
    single_effects: &[f64],
    joint_effect: f64,
    m0: f64,
    necessity_frac: f64,
) -> Result<LocalizationVerdict, String> {
    if top_attr_units.is_empty()
        || single_effects.is_empty()
        || !single_effects.iter().all(|x| x.is_finite())
        || !joint_effect.is_finite()
        || !m0.is_finite()
        || !necessity_frac.is_finite()
        || necessity_frac < 0.0
    {
        return Err("localize: malformed evidence/threshold".into());
    }
    if m0 == 0.0 {
        return Ok(LocalizationVerdict::Undetermined);
    }
    if top_attr_units.iter().any(|&j| j >= single_effects.len()) {
        return Err("localize: attributed unit out of range".into());
    }
    let tau = necessity_frac * m0.abs();
    let top_single = top_attr_units
        .iter()
        .map(|&j| single_effects[j].abs())
        .fold(f64::NEG_INFINITY, f64::max);
    if top_single >= tau && joint_effect.abs() >= tau {
        Ok(LocalizationVerdict::Supported)
    } else if top_single < tau && joint_effect.abs() >= tau {
        Ok(LocalizationVerdict::RedundantOrDistributed)
    } else {
        Ok(LocalizationVerdict::Undetermined)
    }
}

/// 定位后端的诚实状态：缺激活 / 梯度 ⇒ 归因与定位都不可达；缺消融 ⇒ 归因已算、
/// 因果核验不可达。
pub fn localization_status(has_activations: bool, has_gradients: bool, has_ablation: bool) -> Status {
    if !has_activations || !has_gradients {
        return Status::NeedsBackend {
            missing: "L2 activations + L4 gradients for the queried fact".into(),
            would_reach: "attribution scores, then causal localization verdict".into(),
            already_computed: "contract and pure-arithmetic estimators".into(),
        };
    }
    if !has_ablation {
        return Status::NeedsBackend {
            missing: "L2 ablation executor with matched witness".into(),
            would_reach: "specificity matrix + supported/redundant verdict".into(),
            already_computed: "attribution score vector".into(),
        };
    }
    Status::Ready
}

fn require<'a, T>(field: &'a Option<T>, name: &str) -> Result<&'a T, AttributionError> {
    field
        .as_ref()
        .ok_or_else(|| AttributionError::missing(format!("{name}_missing: 声明字段 {name} 未供给")))
}

fn provenance_of(request: &AttributionRequest, estimator: &str, note: &str) -> Value {
    let declared = request.provenance.as_ref();
    json!({
        "estimator": estimator,
        "source": declared.and_then(|p| p.source.clone()).unwrap_or_else(|| "declared_inputs".into()),
        "seed": declared.and_then(|p| p.seed),
        "synthetic_only": declared.and_then(|p| p.synthetic_only).unwrap_or(true),
        "zero_model": true,
        "note": note,
    })
}

fn verdict_str(verdict: LocalizationVerdict) -> &'static str {
    match verdict {
        LocalizationVerdict::Supported => "supported",
        LocalizationVerdict::RedundantOrDistributed => "redundant_or_distributed",
        LocalizationVerdict::Undetermined => "undetermined",
    }
}

/// 由请求产出 `attribution.influence` 读数。
pub fn evaluate_influence(request: &AttributionRequest) -> Result<AttributionReading, AttributionError> {
    let g_train = require(&request.g_train, "g_train")?;
    let g_test = require(&request.g_test, "g_test")?;
    let hessian = require(&request.hessian, "hessian")?;
    let damping = require(&request.damping, "damping")?;
    let value = influence_from_terms(g_test, g_train, hessian, *damping)
        .map_err(|reason| AttributionError::undetermined(format!("influence_undefined: {reason}")))?;
    Ok(AttributionReading {
        schema: SCHEMA_ATTRIBUTION.into(),
        quantity: "influence_up".into(),
        value: Some(Payload::Scalar(value)),
        reference: Reference::Missing,
        uncertainty: Uncertainty::Undetermined,
        provenance: provenance_of(
            request,
            "influence_first_order",
            "I_up = -g_test^T (H+damping I)^-1 g_train; first-order local approximation, not exact LOO deletion",
        ),
        status: Status::Ready,
        unit: "test_loss_change_per_unit_train_weight".into(),
    })
}

/// 由请求产出 `attribution.self_influence` 读数。
pub fn evaluate_self_influence(
    request: &AttributionRequest,
) -> Result<AttributionReading, AttributionError> {
    let g = require(&request.g, "g")?;
    let hessian = require(&request.hessian, "hessian")?;
    let damping = require(&request.damping, "damping")?;
    let value = self_influence_from_terms(g, hessian, *damping)
        .map_err(|reason| AttributionError::undetermined(format!("self_influence_undefined: {reason}")))?;
    Ok(AttributionReading {
        schema: SCHEMA_ATTRIBUTION.into(),
        quantity: "self_influence_up".into(),
        value: Some(Payload::Scalar(value)),
        reference: Reference::Missing,
        uncertainty: Uncertainty::Undetermined,
        provenance: provenance_of(
            request,
            "self_influence_first_order",
            "I_up(z,z) = -g^T (H+damping I)^-1 g; nonpositive only if H is positive definite (definiteness not supplied)",
        ),
        status: Status::Ready,
        unit: "test_loss_change_per_unit_train_weight".into(),
    })
}

/// 由请求产出 `attribution.integrated_gradients` 读数（线性 margin 读出）。
pub fn evaluate_integrated_gradients(
    request: &AttributionRequest,
) -> Result<AttributionReading, AttributionError> {
    let h = require(&request.h, "h")?;
    let baseline = require(&request.baseline, "baseline")?;
    let steps = require(&request.steps, "steps")?;
    let w = require(&request.margin_weights, "margin_weights")?;
    let ig = integrated_gradients(h, baseline, *steps, |_point| w.clone())
        .map_err(|reason| {
            AttributionError::undetermined(format!("integrated_gradients_undefined: {reason}"))
        })?;
    let m_h = linear_margin(h, w)
        .map_err(|reason| AttributionError::undetermined(format!("margin_undefined: {reason}")))?;
    let m_b = linear_margin(baseline, w)
        .map_err(|reason| AttributionError::undetermined(format!("margin_undefined: {reason}")))?;
    let completeness = m_h - m_b;
    Ok(AttributionReading {
        schema: SCHEMA_ATTRIBUTION.into(),
        quantity: "integrated_gradients".into(),
        value: Some(Payload::Vector(ig)),
        reference: Reference::ClosedForm(completeness),
        uncertainty: Uncertainty::Exact,
        provenance: provenance_of(
            request,
            "integrated_gradients_linear_readout",
            "right-Riemann IG along explicit baseline; completeness sum(IG)=m(h)-m(baseline) exact for linear margin",
        ),
        status: Status::Ready,
        unit: "attribution_score".into(),
    })
}

/// 由请求产出 `attribution.localize` 读数。
pub fn evaluate_localize(request: &AttributionRequest) -> Result<AttributionReading, AttributionError> {
    let has_activations = request.has_activations.unwrap_or(true);
    let has_gradients = request.has_gradients.unwrap_or(true);
    let has_ablation = request.has_ablation.unwrap_or(true);
    if let Status::NeedsBackend {
        missing,
        would_reach,
        already_computed,
    } = localization_status(has_activations, has_gradients, has_ablation)
    {
        return Err(AttributionError::needs_backend(format!(
            "{missing}; would_reach={would_reach}; already_computed={already_computed}"
        )));
    }
    let top_attr_units = require(&request.top_attr_units, "top_attr_units")?;
    let single_effects = require(&request.single_effects, "single_effects")?;
    let joint_effect = require(&request.joint_effect, "joint_effect")?;
    let m0 = require(&request.m0, "m0")?;
    let necessity_frac = require(&request.necessity_frac, "necessity_frac")?;
    let verdict = localize(
        top_attr_units,
        single_effects,
        *joint_effect,
        *m0,
        *necessity_frac,
    )
    .map_err(|reason| AttributionError::undetermined(format!("localization_undefined: {reason}")))?;
    Ok(AttributionReading {
        schema: SCHEMA_ATTRIBUTION.into(),
        quantity: "localization_verdict".into(),
        value: Some(Payload::Verdict(verdict_str(verdict).into())),
        reference: Reference::Missing,
        uncertainty: Uncertainty::Exact,
        provenance: provenance_of(
            request,
            "localization_threshold_verdict",
            "attribution top-k vs single/joint ablation; redundant channels are not a unique location",
        ),
        status: Status::Ready,
        unit: "verdict".into(),
    })
}

/// 由操作名与请求产出读数（四个 operation 的分发入口）。
pub fn evaluate_attribution(
    operation: &str,
    request: &AttributionRequest,
) -> Result<AttributionReading, AttributionError> {
    match operation {
        "attribution.influence" => evaluate_influence(request),
        "attribution.self_influence" => evaluate_self_influence(request),
        "attribution.integrated_gradients" => evaluate_integrated_gradients(request),
        "attribution.localize" => evaluate_localize(request),
        other => Err(AttributionError::undetermined(format!(
            "unknown_operation: {other} 未登记"
        ))),
    }
}

/// 请求端口的载荷标识。
pub fn attribution_request_schema() -> &'static str {
    SCHEMA_ATTRIBUTION_REQUEST
}

#[cfg(test)]
mod tests;
