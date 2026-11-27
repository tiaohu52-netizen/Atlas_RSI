//! 契约类型与常量：四元组读数、请求端口、诚实状态与三态错误。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_SPARSE_FEATURES, SCHEMA_SPARSE_FEATURES_REQUEST};

/// 契约 kind（提案口径；schema 标识见 [`SCHEMA_SPARSE_FEATURES`]）。
pub const KIND: &str = SCHEMA_SPARSE_FEATURES;
/// 请求 kind（激活 / 字典 / 读出 / planted 由调用方注入）。
pub const KIND_REQUEST: &str = SCHEMA_SPARSE_FEATURES_REQUEST;

/// 四个 `@effect=read` operation 的 (operation, input kind, output kind) 表。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    ("sparse_features.encode", KIND_REQUEST, KIND),
    ("sparse_features.dictionary_metrics", KIND_REQUEST, KIND),
    ("sparse_features.feature_effect", KIND_REQUEST, KIND),
    ("sparse_features.identify", KIND_REQUEST, KIND),
];

/// 本组件不做的事（如实声明）。
pub const NON_AUTHORITIES: [&str; 6] = [
    "does not train an SAE or update the model",
    "does not claim a learned atom is a unique model mechanism",
    "does not call reconstruction success feature identification",
    "does not ablate a feature without a declared behavior readout",
    "does not hide scale/permutation/coherence ambiguity",
    "does not upgrade synthetic-only to real_evidence",
];

// ---------------------------------------------------------------------------
// 四元组 + 诚实状态
// ---------------------------------------------------------------------------

/// 比较锚。`Missing` 是诚实的「无参照」，不是 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// 闭式参照值。
    ClosedForm(f64),
    /// planted 真值参照（完美方向匹配为 1）。
    PlantedMatch(f64),
    /// 无外部参照。
    Missing,
}

/// 精度声明。`Undetermined` 从不静默替换为 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Uncertainty {
    /// 解析 / 精确（有限闭式和）。
    Exact,
    /// bootstrap 置信区间（由调用方声明；本 crate 不产 bootstrap）。
    BootstrapCi {
        /// 下界。
        lo: f64,
        /// 上界。
        hi: f64,
        /// 抽样次数。
        draws: usize,
    },
    /// 无界可用。
    Undetermined,
}

/// 诚实执行状态（`NeedsBackend` 是延迟状态，不是错误）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 四元组齐备，读数可用。
    Ready,
    /// 输入事实缺失。
    Missing,
    /// 数学不可识别 / 缺参照或界（常数观测、零原子、缺 planted 真值等）。
    Undetermined,
    /// 建边条件不满足（维度 / 行对齐不一致、估计器不混等）。
    Incomparable,
    /// 缺 L2 激活 / 字典 / 读出 / planted 后端，携带 `{缺什么, 补上能走到哪, 已算出什么}`。
    NeedsBackend {
        /// 缺的东西。
        missing: String,
        /// 补上之后能走到哪。
        would_reach: String,
        /// 已经算出的东西。
        already_computed: String,
    },
}

impl Status {
    /// 协议字符串（`ready` / `missing` / `undetermined` / `incomparable` / `needs_backend`）。
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Ready => "ready",
            Status::Missing => "missing",
            Status::Undetermined => "undetermined",
            Status::Incomparable => "incomparable",
            Status::NeedsBackend { .. } => "needs_backend",
        }
    }
}

/// 读数载荷。四个 operation 的产物形状不同，用一份枚举如实承载。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Payload {
    /// 单个标量（如 feature edit 的 Δy）。
    Scalar(f64),
    /// 向量。
    Vector(Vec<f64>),
    /// 字典健康度四元组。
    DictionaryMetrics(DictionaryMetrics),
    /// 每个 planted 原子的最佳匹配（无匹配为 `None`）。
    AtomMatches(Vec<Option<AtomMatch>>),
    /// 编码产物：码、支持、重建与重建 R²。
    Encoded(Encoded),
}

/// 字典健康度四元组。未定义的项留 `None`，不补 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DictionaryMetrics {
    /// 重建 `R² = 1 - SSE/SST`；常数观测（`SST = 0`）时 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    /// 平均 L0：`mean_i 1[f_ij > τ]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_l0: Option<f64>,
    /// 死特征数：`#{j : max_i f_ij ≤ τ}`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_features: Option<usize>,
    /// 原子间最大绝对余弦；少于 2 个原子或存在零原子时 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<f64>,
}

/// 编码产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Encoded {
    /// 稀疏码 `f = max(0, W_e h + b_e)`（n×m）。
    pub codes: Vec<Vec<f64>>,
    /// 支持（`code > τ`）；未声明阈值时 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support: Option<Vec<Vec<bool>>>,
    /// 重建 `ĥ = W_d f + b_d`；未声明 decoder 时 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruction: Option<Vec<Vec<f64>>>,
    /// 重建 R²；常数观测（`SST = 0`）时 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruction_r2: Option<f64>,
}

/// 一个 planted 原子的最佳方向匹配。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AtomMatch {
    /// 匹配到的 learned 原子下标。
    pub atom: usize,
    /// 最佳绝对余弦；尺度不由此恢复。
    pub best_abs_cos: f64,
}

/// 读数（产物 `atlas.sparse_features/1`）。
///
/// 四元组 `(value, reference, uncertainty, provenance)` + 身份 + 状态 + 单位。
/// 降级状态（`missing` / `undetermined` / `incomparable` / `needs_backend`）在读数内
/// 如实携带，含已算出的部分结果，不折叠成协议错误，也不补 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 实际求值的 operation id。
    pub operation: String,
    /// 量名（`sparse_codes` / `dictionary_metrics` / `feature_effect` / `atom_matches`）。
    pub quantity: String,
    /// 读数载荷；降级时可为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Payload>,
    /// 比较锚。
    pub reference: Reference,
    /// 精度声明。
    pub uncertainty: Uncertainty,
    /// 溯源（含 synthetic-only 声明）。
    pub provenance: String,
    /// 诚实状态。
    pub status: Status,
    /// 单位。
    pub unit: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// 请求（输入端口 `atlas.sparse_features_request/1`）。
///
/// 四个 operation 共用一份请求；每个 operation 只消费自己需要的字段，缺字段按三态
/// 语义处理（见各 `evaluate_*`）。所有阈值、字典、读出与 planted 真值均为显式输入。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseFeaturesRequest {
    /// 选择的 operation（统一入口用；端口路由会覆盖）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    /// 激活矩阵 `H`（n×d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations: Option<Vec<Vec<f64>>>,
    /// 编码器 `W_e`（m×d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder: Option<Vec<Vec<f64>>>,
    /// 编码器偏置 `b_e`（m）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_bias: Option<Vec<f64>>,
    /// 解码器 `W_d`（m×d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder: Option<Vec<Vec<f64>>>,
    /// 解码器偏置 `b_d`（d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_bias: Option<Vec<f64>>,
    /// 预计算稀疏码（n×m）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codes: Option<Vec<Vec<f64>>>,
    /// L0 阈值 `τ`（显式输入，不是常量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// 选定的字典原子（feature_effect）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atom: Option<Vec<f64>>,
    /// 行为读出权重 `w`（feature_effect）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_weights: Option<Vec<f64>>,
    /// 行为读出偏置（仅作声明，不进入 Δy 算术）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_bias: Option<f64>,
    /// code 编辑量 `Δ`（feature_effect）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// 学到的字典原子（identify / coherence）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned_atoms: Option<Vec<Vec<f64>>>,
    /// planted 真值原子（identify；缺 ⇒ `undetermined`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planted_atoms: Option<Vec<Vec<f64>>>,
    /// 编码算法声明（如 `linear_relu`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<String>,
    /// SAE 正则 `λ`（仅作溯源声明；本 crate 不训练）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// 范数约定（如 `l2` / `l1`；尺度不可识别时如实声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm_convention: Option<String>,
    /// 字典来源（如 `synthetic_sim` / `external_sae`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// 随机种子（仅作溯源声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// synthetic-only 声明（缺省不升级为 `real_evidence`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_only: Option<bool>,
    /// 单位声明（feature_effect 的 Δy 单位）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

// ---------------------------------------------------------------------------
// 三态错误
// ---------------------------------------------------------------------------

/// 求值失败：三态，携带原因。仅用于结构性的请求问题（未知 operation、缺显式输入），
/// 估计量自身的降级状态走 [`Reading::status`]。
#[derive(Debug, Clone, PartialEq)]
pub enum SparseFeaturesError {
    /// 显式输入缺失（如阈值、Δ）。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2 激活 / 字典 / 读出 / planted 后端。
    NeedsBackend(String),
}

impl SparseFeaturesError {
    /// 缺显式输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SparseFeaturesError::Missing(reason.into())
    }

    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SparseFeaturesError::Undetermined(reason.into())
    }

    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SparseFeaturesError::NeedsBackend(reason.into())
    }

    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            SparseFeaturesError::Missing(reason)
            | SparseFeaturesError::Undetermined(reason)
            | SparseFeaturesError::NeedsBackend(reason) => reason,
        }
    }
}
