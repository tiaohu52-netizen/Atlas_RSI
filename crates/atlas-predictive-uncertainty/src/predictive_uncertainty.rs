//! 模型自身预测分布的不确定度 / 校准（X3 裁决接入）。
//!
//! X3 的对象是「模型对任务 T 的**自身预测分布**」：语义熵（按意义聚类）、认知-偶然分解
//! （BALD / MI = KL 恒等式）、置信度校准（ECE / 可靠性图）与 split-conformal 覆盖。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的采样概率 + 蕴含聚类 id、ensemble 概率 + 权重、置信度 + 标签、
//! 校准集分数。本模块不生成采样、不做蕴含聚类、不产 ensemble / 参数后验、不加载模型、
//! 不执行前向。缺这些 backend ⇒ [`PredictiveUncertaintyError::NeedsBackend`]。
//!
//! # 诚实边界
//!
//! token 级熵复用既有 `atlas.entropy` 公式作 building block，不重造；本模块新增的是
//! 跨采样 / 簇 / ensemble / 标签的复合量。每个读数是 `(value, reference, uncertainty,
//! provenance)` 四元组 + 状态：缺参照 ⇒ [`Reference::Missing`]；缺精度界 ⇒
//! [`Uncertainty::Undetermined`]；缺 backend ⇒ [`Status::NeedsBackend`]。
//!
//! 与 `uncertainty.*`（测量误差传播）、`prescribe.calibrate`（训练增益排序）不混：
//! 对象是模型输出分布本身，不是测量误差、也不是训练增益。

use atlas_formula::{library, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{SCHEMA_PREDICTIVE_UNCERTAINTY, SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST};

/// 契约 kind（提案口径；schema 标识见 [`SCHEMA_PREDICTIVE_UNCERTAINTY`]）。
pub const KIND: &str = SCHEMA_PREDICTIVE_UNCERTAINTY;
/// 请求 kind（采样 / ensemble / 标签 / 校准集由调用方注入）。
pub const KIND_REQUEST: &str = SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST;

/// 四个 `@effect=read` operation 的 (operation, input kind, output kind) 表。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    ("predictive_uncertainty.semantic_entropy", KIND_REQUEST, KIND),
    ("predictive_uncertainty.decompose", KIND_REQUEST, KIND),
    ("predictive_uncertainty.calibration", KIND_REQUEST, KIND),
    ("predictive_uncertainty.conformal", KIND_REQUEST, KIND),
];

/// 本组件不做的事（如实声明）。
pub const NON_AUTHORITIES: [&str; 8] = [
    "does not decide for the user",
    "does not train or fine-tune",
    "does not mutate model weights",
    "does not generate model samples or decode",
    "does not perform entailment clustering",
    "does not produce an ensemble or parameter posterior",
    "does not fabricate a reference when labels are absent",
    "does not upgrade synthetic-only to real_evidence",
];

// ---------------------------------------------------------------------------
// 四元组 + 诚实状态
// ---------------------------------------------------------------------------

/// 精度声明。`Undetermined` 界 ⇒ 结论只能如实记为不可判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Uncertainty {
    /// 解析 / 精确（有限闭式和）。
    Exact,
    /// 蒙特卡洛标准误（如采样 / conformal 试验）。
    StandardError(f64),
    /// 无界可用 —— 从不静默替换为 0。
    Undetermined,
}

/// 比较锚。L1 可以诚实地是 `Missing`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// 闭式参照值。
    ClosedForm(f64),
    /// 无参照（如无标签）。
    Missing,
}

/// 诚实执行状态（`needs_backend` 是延迟状态，不是错误）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 契约 / 公式骨架已定义、未接 backend。
    Defined,
    /// 输入齐，读数已算出。
    Ready,
    /// 缺精度界或缺参照进入比较。
    Undetermined,
    /// L1 无参照如实记（如无标签 ⇒ ECE / conformal `Reference::Missing`）。
    Missing,
    /// 缺生成 / 聚类 / ensemble / 标签 backend，携带 {缺什么, 补上能走到哪, 已算出什么}。
    NeedsBackend {
        /// 缺的东西。
        missing: String,
        /// 补上之后能走到哪。
        would_reach: String,
        /// 已经算出的东西。
        already_computed: String,
    },
}

/// 请求（输入端口 `atlas.predictive_uncertainty_request/1`）。
///
/// 四个 operation 共用一份请求；每个 operation 只消费自己需要的字段，缺字段按三态
/// 语义处理（见各 `evaluate_*`）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PredictiveUncertaintyRequest {
    /// 契约标识（可选，回显用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// `semantic_entropy` 输入：采样概率 + 蕴含聚类 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<Sample>>,
    /// `decompose` 输入：ensemble 成员概率 + 权重。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensemble: Option<Vec<EnsembleMember>>,
    /// `calibration` 输入：confidence（max softmax 概率）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conf: Option<Vec<f64>>,
    /// `calibration` 输入：正确性 0/1（标签，是 reference；缺则不产 ECE）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correct: Option<Vec<f64>>,
    /// `calibration` 输入：bin 数（缺省 10）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bins: Option<usize>,
    /// `conformal` 输入：校准集非一致性分数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scores: Option<Vec<f64>>,
    /// `conformal` 输入：水平 `alpha`（缺省 0.1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// `conformal` 输入：查询分布 `p(y)`（可选，给齐则产预测集）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_probs: Option<Vec<f64>>,
}

/// 一个采样生成：近似概率 + 蕴含聚类 id。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sample {
    /// 采样概率 `p(s_i)`。
    pub prob: f64,
    /// 双向蕴含聚类 id；`None` = 聚类 backend 缺失（本组件不聚类）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<i64>,
}

/// 一个 ensemble 成员：类别概率 + 权重。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnsembleMember {
    /// 成员预测分布 `p_k(y)`。
    pub probs: Vec<f64>,
    /// 成员权重 `w_k`（应和为 1）。
    pub weight: f64,
}

/// 读数（产物 `atlas.predictive_uncertainty/1`）。
///
/// 四元组 `(value, reference, uncertainty, provenance)` + 身份 + 状态 + 单位。
/// `unit` 是类型：nats 与 bits 从不隐式换算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 量名（`semantic_entropy` / `epistemic_mi` / `ece` / `conformal_threshold`）。
    pub quantity: String,
    /// 读数。
    pub value: f64,
    /// 比较锚。
    pub reference: Reference,
    /// 精度声明。
    pub uncertainty: Uncertainty,
    /// 溯源（含 synthetic-only 声明）。
    pub provenance: String,
    /// 诚实状态。
    pub status: Status,
    /// 单位（`nats` / `probability`）。
    pub unit: String,
    /// `decompose` 的完整三元 + `pbar`（仅 decompose 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decomposition: Option<Decomposition>,
    /// `conformal` 的期望覆盖 `k/(n+1)`（仅 conformal 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_coverage: Option<f64>,
    /// `conformal` 的预测集（仅给齐 `query_probs` 时填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_set: Option<Vec<usize>>,
    /// `calibration` 的可靠性图（仅 calibration 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reliability: Option<Vec<ReliabilityBin>>,
}

impl Reading {
    /// 一个 synthetic-only 读数，带闭式锚。
    pub fn synthetic_exact(quantity: impl Into<String>, value: f64, closed: f64, prov: &str) -> Self {
        Reading {
            schema: SCHEMA_PREDICTIVE_UNCERTAINTY.into(),
            quantity: quantity.into(),
            value,
            reference: Reference::ClosedForm(closed),
            uncertainty: Uncertainty::Exact,
            provenance: format!("synthetic-only; {prov}"),
            status: Status::Defined,
            unit: "nats".into(),
            decomposition: None,
            expected_coverage: None,
            prediction_set: None,
            reliability: None,
        }
    }
}

/// 认知 / 偶然分解结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Decomposition {
    /// 总熵 `H[pbar]`。
    pub total: f64,
    /// 偶然项 `Σ_k w_k H[p_k]`。
    pub aleatoric: f64,
    /// 认知项（MI）`H[pbar] - A`。
    pub epistemic_mi: f64,
    /// 认知项（KL）`Σ_k w_k KL(p_k‖pbar)`；权重和为 1 时与 MI 相等。
    pub epistemic_kl: f64,
    /// 混合分布 `pbar = Σ_k w_k p_k`。
    pub pbar: Vec<f64>,
}

/// 可靠性图的一个非空 bin。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReliabilityBin {
    /// bin 序号。
    pub index: usize,
    /// 平均 confidence。
    pub confidence: f64,
    /// 平均正确率。
    pub accuracy: f64,
    /// 样本数。
    pub count: usize,
}

// ---------------------------------------------------------------------------
// 三态错误
// ---------------------------------------------------------------------------

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum PredictiveUncertaintyError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L3 生成 / 聚类 / ensemble / 标签 backend。
    NeedsBackend(String),
}

impl PredictiveUncertaintyError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        PredictiveUncertaintyError::Missing(reason.into())
    }

    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        PredictiveUncertaintyError::Undetermined(reason.into())
    }

    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        PredictiveUncertaintyError::NeedsBackend(reason.into())
    }

    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            PredictiveUncertaintyError::Missing(reason)
            | PredictiveUncertaintyError::Undetermined(reason)
            | PredictiveUncertaintyError::NeedsBackend(reason) => reason,
        }
    }
}

// ---------------------------------------------------------------------------
// 公式骨架（纯算术；无逐算子名分支）
// ---------------------------------------------------------------------------

/// Shannon 熵（nats）。输入须是归一化分布。
///
/// 定义只有一份：`crates/atlas-formula/formulas/model_math.atlas` 的
/// `entropy(p, floor) = 0.0 - sum(p .* log(clamp(p, floor, 1.0)), vocab)`。
/// `floor` 取最小正次正规数 `2^-1074`：clamp 对正概率是恒等，零项按 `0 ln 0 = 0`
/// 归零（公式在 H = 0 给规范正零）。
pub fn entropy(p: &[f64]) -> f64 {
    match library().eval(
        "entropy",
        &[Value::Vector(p.to_vec()), Value::Scalar(f64::from_bits(1))],
    ) {
        Some(Ok(Value::Scalar(value))) => value,
        // 非有限载荷由公式报错；以 NaN 传播，不折成 0。
        _ => f64::NAN,
    }
}

/// 温度缩放 softmax。对任意 `T > 0` argmax 不变（Guo 2017）。
pub fn softmax(logits: &[f64], t: f64) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits.iter().map(|&z| ((z - max) / t).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&x| x / s).collect()
}

/// 离散语义熵（Kuhn 2023 / Farquhar 2024）：按共享意义聚类，
/// `p(c) = Σ_{i∈c} p(s_i)`，`SE = -Σ_c p(c) ln p(c)`。
/// `cluster_ids` 是蕴含聚类结果（真实模型上由 backend 产出；此处注入）。
/// 表面 / token 熵**不是**这个量。
pub fn semantic_entropy(probs: &[f64], cluster_ids: &[i64]) -> f64 {
    let mut mass: BTreeMap<i64, f64> = BTreeMap::new();
    for (&p, &c) in probs.iter().zip(cluster_ids.iter()) {
        *mass.entry(c).or_insert(0.0) += p;
    }
    let total: f64 = mass.values().sum();
    let m: Vec<f64> = mass.values().map(|&x| x / total).collect();
    entropy(&m)
}

/// 认知 / 偶然分解（Depeweg 2018；BALD 恒等式）：
/// `pbar = Σ_k w_k p_k`；总 `H[pbar]`；偶然 `Σ_k w_k H[p_k]`；
/// 认知 `H[pbar] - A = Σ_k w_k KL(p_k‖pbar) = I[y;k]`。
pub fn decompose(ensemble: &[Vec<f64>], weights: &[f64]) -> Decomposition {
    let y = ensemble[0].len();
    let mut pbar = vec![0.0_f64; y];
    for (k, pk) in ensemble.iter().enumerate() {
        for j in 0..y {
            pbar[j] += weights[k] * pk[j];
        }
    }
    let total = entropy(&pbar);
    let aleatoric: f64 = ensemble
        .iter()
        .enumerate()
        .map(|(k, pk)| weights[k] * entropy(pk))
        .sum();
    let epistemic_kl: f64 = ensemble
        .iter()
        .enumerate()
        .map(|(k, pk)| {
            let kl: f64 = pk
                .iter()
                .zip(pbar.iter())
                .map(|(&a, &b)| if a > 0.0 { a * (a / b).ln() } else { 0.0 })
                .sum();
            weights[k] * kl
        })
        .sum();
    Decomposition {
        total,
        aleatoric,
        epistemic_mi: total - aleatoric,
        epistemic_kl,
        pbar,
    }
}

/// 期望校准误差（Guo 2017）：`Σ_b (n_b/N)|acc_b - conf_b|`。
/// `conf` = max softmax 概率，`correct` = 1/0（标签，是 reference）。
/// 无标签 ⇒ 无 reference，调用方须如实记 `Reference::Missing`。
pub fn ece(conf: &[f64], correct: &[f64], bins: usize) -> f64 {
    let n = conf.len() as f64;
    let mut sum_w = vec![0.0_f64; bins];
    let mut sum_c = vec![0.0_f64; bins];
    let mut sum_a = vec![0.0_f64; bins];
    for i in 0..conf.len() {
        let b = ((conf[i] * bins as f64) as usize).min(bins - 1);
        sum_w[b] += 1.0;
        sum_c[b] += conf[i];
        sum_a[b] += correct[i];
    }
    let mut e = 0.0;
    for b in 0..bins {
        if sum_w[b] > 0.0 {
            let cb = sum_c[b] / sum_w[b];
            let ab = sum_a[b] / sum_w[b];
            e += (sum_w[b] / n) * (ab - cb).abs();
        }
    }
    e
}

/// 可靠性图：每个非空 bin 的 (confidence, accuracy, count)。
pub fn reliability_bins(conf: &[f64], correct: &[f64], bins: usize) -> Vec<ReliabilityBin> {
    let mut sum_w = vec![0.0_f64; bins];
    let mut sum_c = vec![0.0_f64; bins];
    let mut sum_a = vec![0.0_f64; bins];
    for i in 0..conf.len() {
        let b = ((conf[i] * bins as f64) as usize).min(bins - 1);
        sum_w[b] += 1.0;
        sum_c[b] += conf[i];
        sum_a[b] += correct[i];
    }
    (0..bins)
        .filter(|&b| sum_w[b] > 0.0)
        .map(|b| ReliabilityBin {
            index: b,
            confidence: sum_c[b] / sum_w[b],
            accuracy: sum_a[b] / sum_w[b],
            count: sum_w[b] as usize,
        })
        .collect()
}

/// split-conformal 阈值（Angelopoulos & Bates 2021）：第 k 小分数，
/// `k = ceil((n+1)(1-alpha))`；`k > n` ⇒ `+inf`（诚实退化为全集）。
pub fn conformal_threshold(scores: &[f64], alpha: f64) -> f64 {
    let n = scores.len();
    let k = ((n + 1) as f64 * (1.0 - alpha)).ceil() as usize;
    if k > n {
        return f64::INFINITY;
    }
    let mut s = scores.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[k - 1]
}

/// 连续可交换分数下的边际覆盖 `k/(n+1)`。
pub fn conformal_expected_coverage(n: usize, alpha: f64) -> f64 {
    let k = ((n + 1) as f64 * (1.0 - alpha)).ceil();
    k / (n + 1) as f64
}

/// 分类预测集 `C(x) = {y : 1 - p_y ≤ q}`（非一致性 `1 - p_y`）。
pub fn prediction_set(p: &[f64], q: f64) -> Vec<usize> {
    p.iter()
        .enumerate()
        .filter(|(_, &py)| 1.0 - py <= q)
        .map(|(j, _)| j)
        .collect()
}

/// 蕴含聚类 / ensemble / 标签 backend 缺失时的诚实状态。
pub fn semantic_entropy_status(has_samples: bool, has_entailment: bool) -> Status {
    match (has_samples, has_entailment) {
        (true, true) => Status::Ready,
        (false, _) => Status::NeedsBackend {
            missing: "sampled generations from the model (L3 decode)".into(),
            would_reach: "cluster masses + semantic entropy".into(),
            already_computed: "contract + formula skeleton (defined)".into(),
        },
        (true, false) => Status::NeedsBackend {
            missing: "bidirectional-entailment clustering of samples".into(),
            would_reach: "semantic (not surface) entropy".into(),
            already_computed: "surface entropy over raw samples".into(),
        },
    }
}

// ---------------------------------------------------------------------------
// 四个 operation 的求值器
// ---------------------------------------------------------------------------

/// `predictive_uncertainty.semantic_entropy`：采样概率 + 蕴含聚类 ⇒ 语义熵。
pub fn evaluate_semantic_entropy(
    request: &PredictiveUncertaintyRequest,
) -> Result<Reading, PredictiveUncertaintyError> {
    let samples = request.samples.as_ref().ok_or_else(|| {
        PredictiveUncertaintyError::needs_backend(
            "samples_missing: no sampled generations were injected; this crate does not decode",
        )
    })?;
    if samples.is_empty() {
        return Err(PredictiveUncertaintyError::missing(
            "samples_empty: semantic entropy needs at least one sample",
        ));
    }
    let mut probs = Vec::with_capacity(samples.len());
    let mut cluster_ids = Vec::with_capacity(samples.len());
    for sample in samples {
        if !sample.prob.is_finite() || sample.prob < 0.0 {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "sample_prob_invalid: prob must be finite and non-negative, got {}",
                sample.prob
            )));
        }
        let cluster = sample.cluster_id.ok_or_else(|| {
            PredictiveUncertaintyError::needs_backend(
                "entailment_clustering_missing: cluster_id is None; this crate does not cluster",
            )
        })?;
        probs.push(sample.prob);
        cluster_ids.push(cluster);
    }
    let total: f64 = probs.iter().sum();
    if !(total > 0.0) {
        return Err(PredictiveUncertaintyError::undetermined(
            "sample_mass_zero: sample probabilities sum to 0 ⇒ cluster masses undefined",
        ));
    }
    let se = semantic_entropy(&probs, &cluster_ids);
    Ok(Reading {
        schema: SCHEMA_PREDICTIVE_UNCERTAINTY.into(),
        quantity: "semantic_entropy".into(),
        value: se,
        reference: Reference::ClosedForm(se),
        uncertainty: Uncertainty::Exact,
        provenance: "synthetic-only; injected sample probabilities and entailment cluster ids".into(),
        status: Status::Ready,
        unit: "nats".into(),
        decomposition: None,
        expected_coverage: None,
        prediction_set: None,
        reliability: None,
    })
}

/// `predictive_uncertainty.decompose`：ensemble 概率 + 权重 ⇒ 认知 / 偶然分解。
pub fn evaluate_decompose(
    request: &PredictiveUncertaintyRequest,
) -> Result<Reading, PredictiveUncertaintyError> {
    let ensemble = request.ensemble.as_ref().ok_or_else(|| {
        PredictiveUncertaintyError::needs_backend(
            "ensemble_missing: no ensemble/posterior injected; this crate does not produce one",
        )
    })?;
    if ensemble.is_empty() {
        return Err(PredictiveUncertaintyError::missing(
            "ensemble_empty: decomposition needs at least one member",
        ));
    }
    let y = ensemble[0].probs.len();
    if y == 0 {
        return Err(PredictiveUncertaintyError::missing(
            "ensemble_member_empty: member distribution has no classes",
        ));
    }
    let mut members = Vec::with_capacity(ensemble.len());
    let mut weights = Vec::with_capacity(ensemble.len());
    for member in ensemble {
        if member.probs.len() != y {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "ensemble_cardinality_mismatch: expected {y} classes, got {}",
                member.probs.len()
            )));
        }
        if !member.weight.is_finite() || member.weight < 0.0 {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "ensemble_weight_invalid: weight must be finite and non-negative, got {}",
                member.weight
            )));
        }
        members.push(member.probs.clone());
        weights.push(member.weight);
    }
    let wsum: f64 = weights.iter().sum();
    if !(wsum > 0.0) {
        return Err(PredictiveUncertaintyError::undetermined(
            "ensemble_weight_sum_zero: weights sum to 0 ⇒ mixture undefined",
        ));
    }
    if (wsum - 1.0).abs() > 1e-9 {
        return Err(PredictiveUncertaintyError::undetermined(format!(
            "ensemble_weights_not_normalized: weights sum to {wsum}, expected 1"
        )));
    }
    let d = decompose(&members, &weights);
    Ok(Reading {
        schema: SCHEMA_PREDICTIVE_UNCERTAINTY.into(),
        quantity: "epistemic_mi".into(),
        value: d.epistemic_mi,
        reference: Reference::ClosedForm(d.total - d.aleatoric),
        uncertainty: Uncertainty::Exact,
        provenance: "synthetic-only; injected ensemble probabilities and weights".into(),
        status: Status::Ready,
        unit: "nats".into(),
        decomposition: Some(d),
        expected_coverage: None,
        prediction_set: None,
        reliability: None,
    })
}

/// `predictive_uncertainty.calibration`：confidence + 标签 ⇒ ECE + 可靠性图。
pub fn evaluate_calibration(
    request: &PredictiveUncertaintyRequest,
) -> Result<Reading, PredictiveUncertaintyError> {
    let conf = request.conf.as_ref().ok_or_else(|| {
        PredictiveUncertaintyError::missing("conf_missing: calibration needs confidence values")
    })?;
    let correct = request.correct.as_ref().ok_or_else(|| {
        PredictiveUncertaintyError::missing(
            "labels_absent: ECE needs correctness labels as reference; this crate does not fabricate them",
        )
    })?;
    if conf.is_empty() {
        return Err(PredictiveUncertaintyError::missing(
            "conf_empty: calibration needs at least one prediction",
        ));
    }
    if conf.len() != correct.len() {
        return Err(PredictiveUncertaintyError::undetermined(format!(
            "calibration_length_mismatch: conf has {} rows, correct has {}",
            conf.len(),
            correct.len()
        )));
    }
    let bins = request.bins.unwrap_or(10);
    if bins == 0 {
        return Err(PredictiveUncertaintyError::undetermined(
            "bins_zero: bin count must be positive",
        ));
    }
    for (i, (&c, &a)) in conf.iter().zip(correct.iter()).enumerate() {
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "conf_invalid: conf[{i}] = {c} must be finite in [0, 1]"
            )));
        }
        if !a.is_finite() || !(0.0..=1.0).contains(&a) {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "correct_invalid: correct[{i}] = {a} must be finite in [0, 1]"
            )));
        }
    }
    let e = ece(conf, correct, bins);
    let reliability = reliability_bins(conf, correct, bins);
    Ok(Reading {
        schema: SCHEMA_PREDICTIVE_UNCERTAINTY.into(),
        quantity: "ece".into(),
        value: e,
        reference: Reference::Missing,
        uncertainty: Uncertainty::Undetermined,
        provenance: "synthetic-only; injected confidences and correctness labels".into(),
        status: Status::Ready,
        unit: "probability".into(),
        decomposition: None,
        expected_coverage: None,
        prediction_set: None,
        reliability: Some(reliability),
    })
}

/// `predictive_uncertainty.conformal`：校准集分数 + alpha ⇒ 阈值 / 覆盖 / 预测集。
pub fn evaluate_conformal(
    request: &PredictiveUncertaintyRequest,
) -> Result<Reading, PredictiveUncertaintyError> {
    let scores = request.scores.as_ref().ok_or_else(|| {
        PredictiveUncertaintyError::missing(
            "scores_missing: conformal needs calibration nonconformity scores",
        )
    })?;
    if scores.is_empty() {
        return Err(PredictiveUncertaintyError::missing(
            "scores_empty: conformal needs at least one calibration score",
        ));
    }
    let alpha = request.alpha.unwrap_or(0.1);
    if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
        return Err(PredictiveUncertaintyError::undetermined(format!(
            "alpha_invalid: alpha = {alpha} must be finite in (0, 1)"
        )));
    }
    for (i, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(PredictiveUncertaintyError::undetermined(format!(
                "score_invalid: scores[{i}] = {s} must be finite"
            )));
        }
    }
    let q = conformal_threshold(scores, alpha);
    let cov = conformal_expected_coverage(scores.len(), alpha);
    let prediction_set = request
        .query_probs
        .as_ref()
        .map(|p| prediction_set(p, q));
    Ok(Reading {
        schema: SCHEMA_PREDICTIVE_UNCERTAINTY.into(),
        quantity: "conformal_threshold".into(),
        value: q,
        reference: Reference::ClosedForm(q),
        uncertainty: Uncertainty::Exact,
        provenance: "synthetic-only; injected calibration scores and alpha".into(),
        status: Status::Ready,
        unit: "probability".into(),
        decomposition: None,
        expected_coverage: Some(cov),
        prediction_set,
        reliability: None,
    })
}
