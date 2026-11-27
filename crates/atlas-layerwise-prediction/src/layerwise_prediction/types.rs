//! 契约类型与常量：四元组读数、请求端口与诚实状态。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_LAYERWISE_PREDICTION, SCHEMA_LAYERWISE_PREDICTION_REQUEST};

/// 契约 kind（提案口径；schema 标识见 [`SCHEMA_LAYERWISE_PREDICTION`]）。
pub const KIND: &str = SCHEMA_LAYERWISE_PREDICTION;
/// 请求 kind（隐藏状态 / unembedding / 校准划分 / 阈值由调用方注入）。
pub const KIND_REQUEST: &str = SCHEMA_LAYERWISE_PREDICTION_REQUEST;

/// 三个 `@effect=read` operation 的 (operation, input kind, output kind) 表。
pub const OPERATIONS: [(&str, &str, &str); 3] = [
    ("layerwise_prediction.logit_lens", KIND_REQUEST, KIND),
    ("layerwise_prediction.tuned_lens", KIND_REQUEST, KIND),
    ("layerwise_prediction.convergence", KIND_REQUEST, KIND),
];

/// 本组件不做的事（如实声明）。
pub const NON_AUTHORITIES: [&str; 11] = [
    "does not claim an intermediate decoded distribution is the model's belief",
    "does not call a lens readout a causal effect",
    "does not train or modify model weights",
    "does not fit a tuned lens on the evaluation split",
    "does not select a convergence threshold without a declared input",
    "does not upgrade synthetic-only to real_evidence",
    "does not own final-output uncertainty (predictive_uncertainty owns it)",
    "does not own representation geometry such as CKA or Procrustes",
    "does not recover logits components destroyed by a low-rank projection",
    "does not compute bootstrap confidence intervals over probe samples",
    "does not apply or infer a layer-norm convention from a model name",
];

// ---------------------------------------------------------------------------
// 四元组 + 诚实状态
// ---------------------------------------------------------------------------

/// 比较锚。L3 的最终分布可以诚实地是 `Missing`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// 模型最终层分布（L3 读数）。
    FinalDistribution,
    /// 闭式参照值（如可逆仿射夹具的精确恢复）。
    ClosedForm(f64),
    /// 无参照（如无 final logits）。
    Missing,
}

/// 精度声明。`Undetermined` 界 ⇒ 结论只能如实记为不可判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Uncertainty {
    /// 解析 / 精确（有限闭式和）。
    Exact,
    /// bootstrap 置信区间（以 probe 样本为重采样单位；本卷不实现，故不出现）。
    BootstrapCi {
        /// 下界。
        lo: f64,
        /// 上界。
        hi: f64,
        /// 重采样次数。
        draws: usize,
    },
    /// 无界可用 —— 从不静默替换为 0。
    Undetermined,
}

/// 诚实执行状态（`needs_backend` 是延迟状态，不是错误）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 输入齐，读数已算出。
    Ready,
    /// L3 无参照如实记（如无 final logits）。
    Missing,
    /// 数学不适用 / 前提不成立（如无层满足阈值、Gram 奇异）。
    Undetermined,
    /// 校准/评估不可比（如分布外或温标不一致）。
    Incomparable,
    /// 缺隐藏状态 / unembedding / 最终分布 / 校准划分 backend，
    /// 携带 `{缺什么, 补上能走到哪, 已算出什么}`。
    NeedsBackend {
        /// 缺的东西。
        missing: String,
        /// 补上之后能走到哪。
        would_reach: String,
        /// 已经算出的东西。
        already_computed: String,
    },
}

/// 读数载荷：标量或向量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Payload {
    /// 标量（如平均 KL、收敛层号）。
    Scalar(f64),
    /// 向量（如逐层摘要）。
    Vector(Vec<f64>),
}

/// 一个站点的逐层指标。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerMetrics {
    /// 站点序号（声明顺序）。
    pub layer: usize,
    /// 平均 `KL(p_L || p_l)`（nats）。
    pub mean_kl: f64,
    /// top-1 一致率 `mean[argmax p_L = argmax p_l]`。
    pub top1_agreement: f64,
    /// probe 样本数。
    pub n: usize,
}

/// 仿射 tuned lens：`z ≈ h W + b`，`weights[h_feature][vocab]` 即 `d × V`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AffineLens {
    /// 权重 `d × V`。
    pub weights: Vec<Vec<f64>>,
    /// 偏置 `V`。
    pub bias: Vec<f64>,
}

/// 读数（产物 `atlas.layerwise_prediction/1`）。
///
/// 四元组 `(value, reference, uncertainty, provenance)` + 身份 + 状态 + 单位。
/// `unit` 是类型：nats / probability / layer_index 从不隐式换算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 量名（`logit_lens` / `tuned_lens` / `convergence_layer`）。
    pub quantity: String,
    /// 读数。
    pub value: Option<Payload>,
    /// 比较锚。
    pub reference: Reference,
    /// 精度声明。
    pub uncertainty: Uncertainty,
    /// 溯源（含 synthetic-only 声明）。
    pub provenance: String,
    /// 诚实状态。
    pub status: Status,
    /// 单位（`nats` / `probability` / `layer_index`）。
    pub unit: String,
    /// 逐层指标（logit_lens / tuned_lens / convergence 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<LayerMetrics>>,
    /// 拟合出的仿射 lens（仅 tuned_lens 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affine: Option<AffineLens>,
    /// 首个满足双阈值的层号（仅 convergence 填充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub earliest_layer: Option<usize>,
    /// 无层满足阈值时的事实说明（不补 0、不补最后一层）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_layer_reason: Option<String>,
    /// 非 ready 或精度缺失时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

// ---------------------------------------------------------------------------
// 请求（输入端口 atlas.layerwise_prediction_request/1）
// ---------------------------------------------------------------------------

/// 声明 unembedding（矩阵 + 偏置 + 词表引用）；不从模型名推断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Unembedding {
    /// 矩阵引用（声明用）。
    pub matrix_ref: String,
    /// 偏置引用（声明用）。
    pub bias_ref: String,
    /// 词表引用（声明用）。
    pub vocab_ref: String,
    /// 矩阵 `V × d`。
    pub matrix: Vec<Vec<f64>>,
    /// 偏置 `V`。
    pub bias: Vec<f64>,
}

/// 站点采用的 norm 约定（声明输入，不是推断）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Norm {
    /// 复用模型最终 norm。
    Final,
    /// 每层独立 norm。
    Own,
    /// 恒等（不做 norm）。
    Identity,
}

/// 一个声明站点：层引用 + norm 约定 + 隐藏状态（行 = probe 样本）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Site {
    /// 层引用（声明用）。
    pub layer_ref: String,
    /// norm 约定（声明输入；本 crate 不应用、不推断）。
    pub norm: Norm,
    /// 隐藏状态，行 = probe 样本，列 = 特征。
    pub hidden: Vec<Vec<f64>>,
}

/// 最终分布参照（L3 读数；可选）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FinalReference {
    /// logits 引用（声明用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_ref: Option<String>,
    /// 分布引用（声明用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution_ref: Option<String>,
    /// 最终 logits，行 = probe 样本（与站点行对齐）。
    pub logits: Vec<Vec<f64>>,
}

/// 一个数据划分：行引用 + 隐藏状态 + 最终 logits（行对齐）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Split {
    /// 行引用（声明用）。
    pub rows_ref: String,
    /// 隐藏状态，行 = 样本。
    pub hidden: Vec<Vec<f64>>,
    /// 最终 logits，行 = 样本。
    pub logits: Vec<Vec<f64>>,
}

/// tuned lens 的校准/评估划分（按样本隔离）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Calibration {
    /// 校准划分。
    pub cal: Split,
    /// 评估划分（不得用于拟合 lens）。
    pub eval: Split,
    /// 划分规则（声明用）。
    pub split_rule: String,
    /// ridge 系数 `λ`（显式输入，非负有限）。
    pub ridge: f64,
}

/// 收敛阈值（显式输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Thresholds {
    /// `τ_KL`（nats，非负有限）。
    pub tau_kl: f64,
    /// `τ_top1`（概率，[0,1]）。
    pub tau_top1: f64,
}

/// bootstrap 请求（本卷不实现 CI；声明后精度记为 undetermined）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Bootstrap {
    /// 重采样次数。
    pub draws: usize,
    /// 种子。
    pub seed: u64,
}

/// 溯源声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 来源（如 `synthetic_sim` / `external_executor`）。
    pub source: String,
    /// 种子（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 是否仅为合成数据（为真时不得升级为 `real_evidence`）。
    #[serde(default)]
    pub synthetic_only: bool,
}

/// 请求（输入端口 `atlas.layerwise_prediction_request/1`）。
///
/// 三个 operation 共用一份请求；每个 operation 只消费自己需要的字段，缺字段按三态
/// 语义处理（见各 `evaluate_*`）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerwisePredictionRequest {
    /// 契约标识（可选，回显用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 模型引用（声明用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// 路径引用（声明用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_ref: Option<String>,
    /// 声明 unembedding（logit_lens / tuned_lens 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unembedding: Option<Unembedding>,
    /// 站点集合（logit_lens 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sites: Option<Vec<Site>>,
    /// 最终分布参照（可选；缺则收敛结论 undetermined）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_reference: Option<FinalReference>,
    /// 校准/评估划分（tuned_lens 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Calibration>,
    /// 收敛阈值（convergence 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thresholds: Option<Thresholds>,
    /// 逐层指标（convergence 需要；由 logit_lens / tuned_lens 产出后注入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_metrics: Option<Vec<LayerMetrics>>,
    /// bootstrap 请求（可选；本卷不实现 CI）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<Bootstrap>,
    /// 溯源声明（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
}

// ---------------------------------------------------------------------------
// 三态错误
// ---------------------------------------------------------------------------

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum LayerwisePredictionError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2 隐藏态 / L3 最终分布 / 校准划分 backend。
    NeedsBackend(String),
}

impl LayerwisePredictionError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LayerwisePredictionError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LayerwisePredictionError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LayerwisePredictionError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            LayerwisePredictionError::Missing(reason)
            | LayerwisePredictionError::Undetermined(reason)
            | LayerwisePredictionError::NeedsBackend(reason) => reason,
        }
    }
}
