//! 契约类型：分布 / 信道 / 联合 / 判决 / LP 口径与三份读数数据模型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SufficiencyError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要更大的 LP 预算或后端。
    NeedsBackend(String),
}

impl SufficiencyError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SufficiencyError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SufficiencyError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SufficiencyError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            SufficiencyError::Missing(reason)
            | SufficiencyError::Undetermined(reason)
            | SufficiencyError::NeedsBackend(reason) => reason,
        }
    }
}

/// 一个有限分布（标签只用于报告，不参与判定）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DistDecl {
    /// 支持点标签。
    #[serde(default)]
    pub labels: Vec<String>,
    /// 概率质量。
    pub p: Vec<f64>,
}

/// 一个信道（行随机矩阵）：`matrix[y][x] = P(output x | input y)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChannelDecl {
    /// 输入（结论变量 Y）标签。
    pub inputs: Vec<String>,
    /// 输出（读数 X）标签。
    pub outputs: Vec<String>,
    /// 行随机矩阵，行主序 `matrix[y * n_outputs + x]`。
    pub matrix: Vec<f64>,
}

/// 三元联合分布 `p[y][x][r]`（行主序 flat）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Joint3Decl {
    /// Y 标签。
    pub y_labels: Vec<String>,
    /// X 标签。
    pub x_labels: Vec<String>,
    /// R 标签。
    pub r_labels: Vec<String>,
    /// 质量，长度 `ny * nx * nr`，行主序 `p[y * nx * nr + x * nr + r]`。
    pub p: Vec<f64>,
}

/// 判决问题（先验 + 动作 + 损失）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionDecl {
    /// 先验（与 channel.inputs 同长）。
    pub prior: Vec<f64>,
    /// 动作标签（缺省用 channel.outputs）。
    #[serde(default)]
    pub actions: Vec<String>,
    /// 损失矩阵 `loss[y][a]`（缺省 0-1 识别损失）。
    #[serde(default)]
    pub loss: Vec<Vec<f64>>,
}

/// 极小 Phase-I 单纯形的数值口径（全部由调用方声明）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LpSettingsDecl {
    /// 视为 0 的容差。
    pub zero: f64,
    /// 主元下限。
    pub pivot_floor: f64,
    /// 最大迭代次数（预算）。
    pub max_pivots: u32,
}

/// 请求（输入端口 `atlas.sufficiency_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SufficiencyRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 模式：`"dpi"` / `"blackwell"` / `"fano"`。
    pub mode: String,
    /// DPI 的三元联合。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint3: Option<Joint3Decl>,
    /// Blackwell 源信道 P。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<ChannelDecl>,
    /// Blackwell 目标信道 Q。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<ChannelDecl>,
    /// Fano 信道。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<ChannelDecl>,
    /// 判决问题（Fano）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionDecl>,
    /// LP 口径（Blackwell）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lp: Option<LpSettingsDecl>,
    /// 归一 / 恒等式容差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_tol: Option<f64>,
    /// DPI 判定容差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_tol: Option<f64>,
    /// Le Cam 不足度二分步数（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_steps: Option<u32>,
}

/// DPI 的四个基本量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DpiQuantities {
    /// `I(Y;X)`。
    pub mi_source: f64,
    /// `I(Y;R)`。
    pub mi_readout: f64,
    /// `I(Y;X|R)`。
    pub loss_as_conditional_mi: f64,
    /// `I(Y;R|X)`。
    pub markov_gap: f64,
}

/// 马尔可夫见证单元。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MarkovWitness {
    /// 最大残差 `|p(x,r|y) − p(x|y)p(r|y)|`。
    pub residual: f64,
    /// 单元 `(y, x, r)`。
    pub cell: (String, String, String),
    /// 该单元的 `p(y,r|x)`。
    pub joint_conditional: f64,
    /// 该单元的 `p(y|x)p(r|x)`（链成立时应等于上一项）。
    pub product: f64,
}

/// DPI 读数（`atlas.sufficiency_dpi/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DpiReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 判定：`holds` / `chain_contradicted` / `undetermined`。
    pub verdict: String,
    /// 四个基本量。
    pub quantities: DpiQuantities,
    /// 信息损失 `I(Y;X) − I(Y;R)`。
    pub loss: f64,
    /// 恒等式校验和。
    pub identity_residual: f64,
    /// 马尔可夫见证（链被否证时给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<MarkovWitness>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// Farkas 分离向量（LP 不可行的可验证证明）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FarkasCertificate {
    /// 分离向量（与 LP 行数同长）。
    pub y: Vec<f64>,
    /// `min_j yᵀA_j`（应 ≥ 0）。
    pub min_column_slack: f64,
    /// `yᵀb`（应 < 0）。
    pub product: f64,
}

/// Le Cam 不足度区间。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LeCamReading {
    /// 下界（不含）：已证不可行的最大 τ。
    pub lower_exclusive: f64,
    /// 上界（含）：已找到核的最小 τ。
    pub upper_inclusive: f64,
    /// 上界对应的核。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<Vec<Vec<f64>>>,
    /// 上界核的实际最大 TV（独立复核值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_max_tv: Option<f64>,
    /// 二分步数。
    pub steps: usize,
    /// 说明。
    pub note: String,
}

/// Blackwell 读数（`atlas.sufficiency_blackwell/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlackwellReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 是否 `P ⪰_B Q`。
    pub dominated: bool,
    /// 核 `K[a][b]`（行随机）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<Vec<Vec<f64>>>,
    /// 独立复核出的最大残差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// 不可行反证（`dominated = false` 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub farkas: Option<FarkasCertificate>,
    /// Le Cam 不足度（声明 `tau_steps` 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub le_cam: Option<LeCamReading>,
    /// 说明。
    pub note: String,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// Fano 读数（`atlas.sufficiency_fano/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FanoReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 结论字母表大小 `|𝒴|`。
    pub alphabet_size: usize,
    /// 互信息 `I(Y;X)`（nats）。
    pub mutual_information: f64,
    /// `H(Y)`（nats）。
    pub entropy_y: f64,
    /// `H(Y|X)`（nats）。
    pub conditional_entropy: f64,
    /// 贝叶斯误差 / 最优判决代价。
    pub bayes_error: f64,
    /// Fano 下界 `(H(Y) − I(Y;X) − ln2) / ln|𝒴|`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fano_lower_bound: Option<f64>,
    /// 下界是否平凡（≤ 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fano_vacuous: Option<bool>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
