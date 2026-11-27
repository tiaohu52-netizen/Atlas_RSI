//! `atlas.training_plan/1` —— 训练处方的**输出契约**。
//!
//! 它不是可执行 DAG（那是 `atlas.plan/1`），也不写权重。它记录：
//! 选什么方法、什么预算、预期改变哪些档、零假设带、可辨识性、缺了什么测量。
//!
//! **为什么每个候选都带 `status` 与 `confidence` 两个字段**：
//! `status` 回答「能不能进入比较」（可达性硬失败就是 rejected）；
//! `confidence` 回答「进入比较后结论有多强」（identifiable / not_identifiable / coverage_gap）。
//! 把两者压成一个字段会让「方法不可达」和「方法有效但测不出」混为一谈。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::projection::{CoverStatus, Diagnostic};

/// 训练处方的 schema 标识。
pub const SCHEMA_TRAINING_PLAN: &str = "atlas.training_plan/1";

/// 证据等级（TRAINING_PLAN §9.2）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceLevel {
    /// 只有架构声明。
    PriorOnly,
    /// 有 50–200 条本地探针。
    LocalProbe,
    /// 有完整训练集测量。
    Corpus,
}

/// 候选置信度（TRAINING_PLAN §7）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// 效应显著且区间不跨 0。
    Identifiable,
    /// 效应落在零假设带内。
    NotIdentifiable,
    /// 两方法组合存在交互，不能按单方法排序。
    JointRequired,
    /// 关键测量缺失，无法判断。
    CoverageGap,
    /// 硬失败（通常是不可达）。
    Rejected,
}

/// 候选状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    /// 通过硬筛，可进入比较。
    Eligible,
    /// 硬失败，不进入后续比较。
    Rejected,
}

/// 处方元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanMeta {
    /// 创建时间。
    pub created_at: String,
    /// 证据等级。
    pub evidence_level: EvidenceLevel,
    /// Atlas 版本。
    pub atlas_version: String,
}

/// 基座引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BaseRef {
    /// 模型 spec。
    pub id: String,
    /// 权重指纹。
    pub weight_hash: String,
    /// 声明产物哈希。
    pub declaration: String,
}

/// 语料引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorpusRef {
    /// 语料名。
    pub id: String,
    /// 流里的章节数。
    pub chapters: usize,
    /// 原始语料指纹。
    pub fingerprint: String,
    /// 画像 schema。
    pub profile: String,
}

/// 预算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Budget {
    /// 显存 GiB。
    pub vram_gib: f64,
    /// 墙钟分钟。
    pub minutes: f64,
}

/// 用户目标。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Objective {
    /// 目标档位。
    pub target_rungs: Vec<String>,
    /// 不许退化的档位。
    pub must_not_degrade: Vec<String>,
    /// 任务区域可达率下限（用户阈值，默认 1.0）；低于它即硬拒绝。
    pub reachability_floor: f64,
    /// 预算。
    pub budget: Budget,
    /// 其他约束（自由字段，但必须原样保留）。
    pub constraints: serde_json::Value,
}

/// 产物引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactRef {
    /// schema 标识。
    pub artifact: String,
    /// 类上限近似方式。
    pub ceiling_approx: String,
    /// `available` / `coverage_gap`。
    pub status: String,
    /// 缺失原因（仅 coverage_gap）。
    pub note: Option<String>,
}

/// 参照集合。M1 没有完整 ideal_model / ideal_traj，必须显式标 gap。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct References {
    /// 理想模型。
    pub ideal_model: ArtifactRef,
    /// 理想轨迹。
    pub ideal_traj: ArtifactRef,
    /// 冻结 manifest。
    pub manifest: ArtifactRef,
}

/// 可达性。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reachability {
    /// 任务区域可达率（0–1）。
    pub task_region: f64,
    /// 90% 区间。
    pub interval: [f64; 2],
    /// 分档可达率；缺失档为 null。
    pub by_rung: BTreeMap<String, Option<f64>>,
    /// 估计依据。
    pub basis: String,
    /// 算子到不了的角色 → 该角色线性参数占比（结构代理，不是 target 能量）。
    pub gaps: BTreeMap<String, f64>,
}

/// 类上限损失估计。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaxEstimate {
    /// bits/char。
    pub value: f64,
    /// 90% 区间。
    pub interval: [f64; 2],
    /// 近似方式。
    pub approx: String,
    /// 说明。
    pub note: String,
}

/// 可学余量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HeadroomEstimate {
    /// bits/char。
    pub value: f64,
    /// 90% 区间。
    pub interval: [f64; 2],
    /// 估计依据。
    pub basis: String,
}

/// 分档剖面。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProfileEstimate {
    /// 各档的**任务需求**（0–1），不是方法预测的 Δ。
    pub rungs: BTreeMap<String, f64>,
    /// 已测档位。
    pub measured: Vec<String>,
    /// 未测档位。
    pub unmeasured: Vec<String>,
    /// 用户目标档位。
    pub target: Vec<String>,
    /// 目标档位上的需求向量与目标向量的余弦（仅在已测交集上）。
    pub alignment: Option<f64>,
    /// 依据（M1 固定为 `task_need_prior`）。
    pub basis: String,
}

/// 零假设带。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullBand {
    /// 匹配 null 家族。
    pub family: String,
    /// seed / realization 数。
    pub seeds: usize,
    /// 5% 分位（bits/char）。
    pub q05: f64,
    /// 中心点（设计口径为 q50；M1 用 seeds 均值近似）。
    pub q50: f64,
    /// 95% 分位。
    pub q95: f64,
    /// 带宽（含 seed 噪声）。
    pub band_width: f64,
    /// 带宽来源。
    pub sources: Vec<String>,
}

/// 选择增益与可辨识性。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectionGain {
    /// 预测增益（bits/char）。
    pub value: f64,
    /// 效应区间。
    pub interval: [f64; 2],
    /// `预测增益 − null 中位数`。
    pub effect: f64,
    /// 是否可辨识。
    pub identifiable: bool,
    /// 说明。
    pub note: String,
}

/// 超参范围。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hyperparameter {
    /// 范围（下界、上界）。
    pub range: [f64; 2],
    /// `low` / `medium` / `high`。
    pub confidence: String,
    /// 来源探针；缺失时写 `coverage_gap`。
    pub source: String,
}

/// 停机 / 护栏规则。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StopRules {
    /// 是否启用 κ 翻转停机（需要后续轨迹审计）。
    pub kappa_flip: bool,
    /// 护栏档位。
    pub rung_guard: Vec<String>,
    /// 可达率下限。
    pub reachability_floor: f64,
    /// `declared` / `declared_not_measured`。
    pub status: String,
}

/// 一个候选方法。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Candidate {
    /// 方法名。
    pub method: String,
    /// 算子类。
    pub operator: String,
    /// 预算（方法特定，自由字段）。
    pub budget: serde_json::Value,
    /// 状态。
    pub status: CandidateStatus,
    /// 可达性。
    pub reachability: Reachability,
    /// 类上限损失。
    pub tax: TaxEstimate,
    /// 可学余量。
    pub headroom: HeadroomEstimate,
    /// 分档需求。
    pub profile: ProfileEstimate,
    /// 零假设带。
    pub null: NullBand,
    /// 选择增益。
    pub selection_gain: SelectionGain,
    /// 超参范围。
    pub hyperparameters: BTreeMap<String, Hyperparameter>,
    /// 停机规则。
    pub stop: StopRules,
    /// 置信度。
    pub confidence: Confidence,
    /// 风险。
    pub risks: Vec<String>,
}

/// 推荐结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Recommendation {
    /// 主推荐；`no_recommendation` 时为 null。
    pub method: Option<String>,
    /// 推荐理由。
    pub why: Vec<String>,
    /// 备选。
    pub alternatives: Vec<String>,
    /// 是否落在 Pareto 前沿。
    pub pareto: bool,
    /// 不可辨识的方法。
    pub not_identifiable: Vec<String>,
    /// 为了给出推荐还缺什么测量。
    pub missing_measurements: Vec<String>,
}

/// 诚实字段。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Honesty {
    /// 方法学限制。
    pub limitations: Vec<String>,
    /// 缺失测量。
    pub missing_measurements: Vec<String>,
    /// 目标档位中未测比例（0–1）。
    pub coverage_gap: f64,
}

/// 溯源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 参与梯度的 batch 数。
    pub probe_batches: usize,
    /// 参与 null 的 seed 数。
    pub seeds: usize,
    /// 输入产物回执。
    pub receipts: Vec<String>,
    /// 决定内容的 sha256；忽略 `meta.created_at` 与本字段，同输入可复算。
    pub digest: String,
}

/// 投影解在处方里的摘要；只保留决策字段，不复制完整候选读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionAssessment {
    /// 投影解的 run 标识。
    pub run: String,
    /// 结构判定状态。
    pub status: CoverStatus,
    /// 投影解的证据等级。
    pub evidence_level: EvidenceLevel,
    /// 选中算子 id，按字典序。
    pub selected_operators: Vec<String>,
    /// 目标角色能量覆盖率。
    pub coverage: f64,
    /// 选中集合的归一化成本。
    pub cost: f64,
    /// 是否覆盖全部目标角色能量。
    pub fully_covered: bool,
    /// 覆盖口径；当前固定为 `structural_only`。
    pub basis: String,
    /// 投影场上的目标角色。
    pub target_roles: Vec<String>,
    /// 投影解给出的 Pareto 算子集合；单点或不可行时为空。
    pub pareto_alternatives: Vec<Vec<String>>,
    /// 投影解声明的缺失测量。
    pub missing_measurements: Vec<String>,
    /// 投影诊断；保留类型与数值，不退化成字符串。
    pub diagnostics: Vec<Diagnostic>,
}

/// 完整训练处方。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrainingPlan {
    /// schema 标识。
    pub schema: String,
    /// 元信息。
    pub meta: PlanMeta,
    /// 基座。
    pub base: BaseRef,
    /// 语料。
    pub corpus: CorpusRef,
    /// 目标。
    pub objective: Objective,
    /// 参照。
    pub references: References,
    /// 投影解结构前置门；未提供时为 null。
    pub projection: Option<ProjectionAssessment>,
    /// 候选。
    pub candidates: Vec<Candidate>,
    /// 推荐。
    pub recommendation: Recommendation,
    /// 裁定权归属：推荐只是提案，**必须**由用户 / 外部执行器裁定后才落地。
    #[serde(default = "default_authority")]
    pub authority: PlanAuthority,
    /// 诚实字段。
    pub honesty: Honesty,
    /// 溯源。
    pub provenance: Provenance,
}

/// 处方的裁定权归属。`requires` 为空 = 未说明，产物不合格。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanAuthority {
    /// 谁提出。
    pub proposer: String,
    /// 需要谁裁定；空 = 未说明。
    pub requires: String,
}

/// 旧产物没有 authority 字段时补的默认值：处方恒为提案，裁定方是用户。
pub fn default_authority() -> PlanAuthority {
    PlanAuthority {
        proposer: "atlas.prescribe".to_string(),
        requires: "user".to_string(),
    }
}

/// 处方的决定内容摘要：忽略 `meta.created_at` 与 `provenance.digest`。
///
/// 同一 probe/profile/calibration/objective ⇒ 同一 digest，即使生成时刻不同。
pub fn content_digest(plan: &TrainingPlan) -> String {
    let value = serde_json::to_value(plan).expect("TrainingPlan 必须可序列化");
    digest_value(&value)
}

fn digest_value(value: &serde_json::Value) -> String {
    let mut v = value.clone();
    if let Some(meta) = v.get_mut("meta").and_then(serde_json::Value::as_object_mut) {
        meta.remove("created_at");
    }
    if let Some(prov) = v
        .get_mut("provenance")
        .and_then(serde_json::Value::as_object_mut)
    {
        prov.remove("digest");
    }
    // 裁定权归属不是「决定内容」：它是常量，不参与 digest，避免加字段改旧摘要。
    if let Some(object) = v.as_object_mut() {
        object.remove("authority");
    }
    let bytes = serde_json::to_vec(&v).expect("JSON 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}

#[cfg(test)]
mod tests;
