//! `atlas.audit/1` —— 训练轨迹审计的**只读契约**。
//!
//! 审计把 `atlas.ideal_traj/1` 的零训练参照、`atlas.traj_trace/1` 的逐步测量
//! 与（可选的）`atlas.ideal/1` 归一化分母接起来，输出：
//!
//! - 逐 step 的档位读数 `R0/R2/R5`（`R1` 是流侧静态量，单独标注；`R3/R4` 缺测量）；
//! - `D_traj,r(t) = 1 − reading` 与 `ρ_traj,r(t) = (D0 − Dt) / D0`；
//! - `ρ_model(t) = (L0 − Lt) / (L0 − L*)` 与 `κ_r = Δρ_traj,r / Δρ_model`；
//! - `sign(Δd_r)` 与首次混合符号的分叉事件；
//! - 每档饱和 step、单调性与粗/细分档顺序；
//! - 按熵/频次/位置的固定分层，以及 t=0 决策区域与最终区域的漂移。
//!
//! 所有缺失值写 null，并给出缺失原因；不用 0 或 1 冒充。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 审计产物的 schema 标识。
pub const SCHEMA_AUDIT: &str = "atlas.audit/1";

/// 外部审计映射的 schema 标识（审计 id → 审计产物）。
pub const SCHEMA_AUDIT_MAP: &str = "atlas.audit_map/1";

/// 审计元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditMeta {
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 构造方式；固定为 `read_only_audit`。
    pub construction: String,
    /// Atlas 版本。
    pub atlas_version: String,
}

/// 审计的输入绑定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditBindings {
    /// `atlas.ideal_traj/1` 的内容摘要。
    pub ideal_traj_digest: String,
    /// 轨迹测量内容摘要（由审计侧计算，锁定被审计的字节）。
    pub trace_digest: String,
    /// probe 文件字节的 sha256。
    pub probe_digest: String,
    /// `atlas.ideal/1` 的内容摘要；未提供时为 null。
    pub ideal_digest: Option<String>,
    /// 模型标识。
    pub model_id: String,
    /// t=0 权重指纹。
    pub weight_hash: String,
    /// 语料标识。
    pub corpus_id: String,
    /// token 流文件字节的 sha256。
    pub stream_sha256: String,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 目标位置数。
    pub n_positions: u64,
}

/// 模型侧归一化分母。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditNormalizer {
    /// `class` / `absolute` / `missing`。
    pub source: String,
    /// t=0 的模型 NLL（来自被审计轨迹）。
    pub l0_nll: Option<f64>,
    /// 类/绝对上限的 NLL。
    pub l_star_nll: Option<f64>,
    /// `L0 − L*`；非正或缺失时为 null。
    pub denominator: Option<f64>,
    /// `usable` / `exceeded` / `missing`。
    pub status: String,
    /// 首次 `ρ_model > 1` 的 step（L* 被训练超越）。
    pub first_exceeded_step: Option<u64>,
    /// 轨迹上的最大 `ρ_model`。
    pub max_rho_model: Option<f64>,
    /// 口径与限制。
    pub note: String,
}

/// 档位在审计中的状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditRung {
    /// 档位 id。
    pub rung: String,
    /// 统计量名。
    pub statistic: String,
    /// 档位轴。
    pub axis: String,
    /// 来自 `atlas.ideal_traj/1` 的状态：`measured` / `proxy` / `dropped` / `missing`。
    pub reference_status: String,
    /// 读数来源：`trace_holdout_hits` / `static` / `independent` / `none`。
    pub reading_source: String,
    /// 轨迹 t=0 读数；静态档为流侧读数。
    pub base_at_t0: Option<f64>,
    /// `atlas.ideal_traj/1` 的 t=0 参照。
    pub reference_base: Option<f64>,
    /// `base_at_t0 − reference_base`；用于证明测量与参照同源。
    pub base_gap: Option<f64>,
    /// 是否进入 `ρ/κ/符号/分叉` 动力学。
    pub used_in_dynamics: bool,
    /// 缺失的测量项。
    pub missing_measurements: Vec<String>,
    /// 口径说明。
    pub note: String,
}

/// 某档位在某 step 的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StepRung {
    /// 档位 id。
    pub rung: String,
    /// 该 step 的读数；缺失时为 null。
    pub reading: Option<f64>,
    /// `1 − reading`：到理想轨迹的归一化距离。
    pub distance: Option<f64>,
    /// `(D0 − Dt) / D0`；`D0 = 0` 或缺失时为 null。
    pub rho: Option<f64>,
    /// 该 step 读数的章节 bootstrap 90% 区间。
    pub bootstrap: Option<[f64; 2]>,
}

/// 一个 step 的审计读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditStep {
    /// 训练步数；0 是训练前。
    pub step: u64,
    /// 按章宏平均 NLL。
    pub nll: f64,
    /// 按章宏平均 top-1 命中率。
    pub hit: f64,
    /// 模型侧进度；归一化分母缺失时为 null。
    pub rho_model: Option<f64>,
    /// 各档读数与距离。
    pub rungs: Vec<StepRung>,
    /// `ΔD_r = D_t − D_{t−1}`；step 0 为 null。
    pub delta_distance: BTreeMap<String, Option<f64>>,
    /// `sign(ΔD_r)`：−1 靠近、+1 远离、0 不动；step 0 为 null。
    pub sign: BTreeMap<String, Option<i64>>,
    /// `Δρ_traj,r / Δρ_model`；分母缺失或过小时为 null。
    pub kappa: BTreeMap<String, Option<f64>>,
    /// 本 step 是否同时出现正负符号（部分档偏离、部分档贴合）。
    pub mixed_sign: bool,
}

/// 首次混合符号事件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditFork {
    /// 是否检测到分叉。
    pub detected: bool,
    /// 首次混合符号的 step。
    pub step: Option<u64>,
    /// 该 step 靠近理想轨迹的档位。
    pub positive: Vec<String>,
    /// 该 step 远离理想轨迹的档位。
    pub negative: Vec<String>,
    /// 口径说明。
    pub note: String,
}

/// 单档饱和读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RungSaturation {
    /// 档位 id。
    pub rung: String,
    /// `ρ_traj,r` 首次 ≥ 0.5 的 step。
    pub half_step: Option<u64>,
    /// `ρ_traj,r` 首次 ≥ 0.9 的 step。
    pub ninety_step: Option<u64>,
    /// 最后一个 step 的 `ρ_traj,r`。
    pub final_rho: Option<f64>,
    /// 相邻 step `ΔD ≤ 0`（距离不增）的比例。
    pub monotonic_fraction: f64,
}

/// 饱和顺序判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditSaturation {
    /// 逐档饱和读数。
    pub by_rung: Vec<RungSaturation>,
    /// `coarse_to_fine` / `fine_to_coarse` / `simultaneous` / `insufficient`。
    pub order: String,
    /// 口径说明。
    pub note: String,
}

/// 分层内单个 bin 的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerBin {
    /// bin 名。
    pub bin: String,
    /// 位置数。
    pub n_positions: u64,
    /// 该 bin 的位置平均 NLL；空 bin 为 null。
    pub nll: Option<f64>,
    /// 该 bin 的位置平均 top-1 命中率；空 bin 为 null。
    pub top1_hit: Option<f64>,
}

/// 一个 step 的分层读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerStep {
    /// 训练步数。
    pub step: u64,
    /// 各 bin 读数。
    pub bins: Vec<LayerBin>,
}

/// 一条分层序列。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerSeries {
    /// 分层轴：`entropy_quartile` / `frequency` / `position`。
    pub stratum: String,
    /// `fixed_t0` / `current_per_step` / `static`。
    pub membership: String,
    /// bin 顺序与名字。
    pub bins: Vec<String>,
    /// 聚合口径。
    pub aggregation: String,
    /// 逐 step 读数。
    pub steps: Vec<LayerStep>,
}

/// t=0 决策区域与最终区域的漂移。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditRegionShift {
    /// t=0 最高熵四分位的位置数。
    pub fixed_high_entropy_positions: u64,
    /// 最终 step 最高熵四分位的位置数。
    pub final_high_entropy_positions: u64,
    /// 两个区域的重合位置数。
    pub overlap: u64,
    /// 重合 / 并集；空集时为 null。
    pub jaccard: Option<f64>,
    /// 口径说明。
    pub note: String,
}

/// 诚实性声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditHonesty {
    /// 证据级别。
    pub evidence_level: String,
    /// 缺失的测量。
    pub missing_measurements: Vec<String>,
    /// 依赖的假设。
    pub assumptions: Vec<String>,
    /// 限制。
    pub limitations: Vec<String>,
}

/// 审计 manifest。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditManifest {
    /// 测量 step 数。
    pub trace_steps: usize,
    /// 进入动力学的档位。
    pub rungs_in_dynamics: Vec<String>,
    /// 静态档位。
    pub static_rungs: Vec<String>,
    /// 缺失档位。
    pub missing_rungs: Vec<String>,
    /// 读数 bootstrap 重采样次数。
    pub bootstrap_resamples: usize,
    /// bootstrap 固定 seed。
    pub bootstrap_seed: u64,
    /// t=0 NLL 与 probe 基线的允许偏差。
    pub nll_tolerance: f64,
    /// t=0 档位读数与参照的允许偏差。
    pub base_gap_tolerance: f64,
    /// 同输入可复算。
    pub recomputable: bool,
}

/// 完整审计产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditArtifact {
    /// schema 标识。
    pub schema: String,
    /// 元信息。
    pub meta: AuditMeta,
    /// 输入绑定。
    pub bindings: AuditBindings,
    /// 归一化分母。
    pub normalizer: AuditNormalizer,
    /// 档位状态。
    pub rungs: Vec<AuditRung>,
    /// 逐 step 读数。
    pub steps: Vec<AuditStep>,
    /// 分叉事件。
    pub fork: AuditFork,
    /// 饱和顺序。
    pub saturation: AuditSaturation,
    /// 分层读数。
    pub layers: Vec<LayerSeries>,
    /// 区域漂移。
    pub region_shift: AuditRegionShift,
    /// 诚实性声明。
    pub honesty: AuditHonesty,
    /// manifest。
    pub manifest: AuditManifest,
    /// 内容摘要；忽略 `meta.created_at` 与 `digest`。
    pub digest: String,
}

/// `atlas.audit_map/1`：外部审计产物按 id 索引。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct AuditMap(pub BTreeMap<String, AuditArtifact>);

impl AuditArtifact {
    /// 按 id 取档位状态。
    pub fn rung(&self, rung: &str) -> Option<&AuditRung> {
        self.rungs.iter().find(|entry| entry.rung == rung)
    }

    /// 按 step 取读数。
    pub fn step(&self, step: u64) -> Option<&AuditStep> {
        self.steps.iter().find(|entry| entry.step == step)
    }
}

/// 重新计算内容摘要。
pub fn content_digest(artifact: &AuditArtifact) -> String {
    let mut normalized = artifact.clone();
    normalized.meta.created_at.clear();
    normalized.digest.clear();
    let bytes = serde_json::to_vec(&normalized).expect("AuditArtifact 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}
