//! `atlas.ideal_traj/1` 保存训练前的轨迹参照。
//!
//! 可接受 token 来自训练语料的 n-gram 后继和已观测 token。
//! R0–R5 分别记录比较方法、基座读数和区分能力。缺少测量时写 `missing`。
//!
//! 审计组件把这份固定参照和后续检查点的测量一起用于计算 `D_traj,r(t)`、`ρ` 和 `κ_r`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ideal::FrozenRef;

/// 理想轨迹产物的 schema 标识。
pub const SCHEMA_IDEAL_TRAJ: &str = "atlas.ideal_traj/1";

/// 可接受集合的最大 n-gram 阶数。
pub const TRAJ_MAX_ORDER: usize = 4;

/// 可接受集合的默认频率阈值：保留概率 ≥ `tau × p_max` 的后继。
pub const DEFAULT_ACCEPTABLE_TAU: f64 = 0.1;

/// 可接受集合的默认容量上限。
pub const DEFAULT_ACCEPTABLE_CAP: usize = 16;

/// 档位判别的默认最小效应量（以基座标准差为单位）。
pub const DEFAULT_MIN_SEPARATION: f64 = 0.2;

/// bootstrap 的固定 seed，保证同输入可复算。
pub const TRAJ_BOOTSTRAP_SEED: u64 = 0x5452_414A;

/// 产物元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajMeta {
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 构造方式；零训练构造固定为 `zero_training`。
    pub construction: String,
    /// Atlas 版本。
    pub atlas_version: String,
}

/// 基座引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajBase {
    /// 模型标识。
    pub model_id: String,
    /// t=0 权重指纹。
    pub weight_hash: String,
    /// 声明产物哈希。
    pub declaration_hash: String,
}

/// 语料与流引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajCorpus {
    /// 语料标识。
    pub id: String,
    /// 原始章级文本路径。
    pub path: String,
    /// 原始语料指纹。
    pub fingerprint: String,
    /// tokenizer 标识。
    pub tokenizer_id: String,
    /// 词表大小。
    pub vocab_size: usize,
    /// 流里的章节总数。
    pub n_chapters: usize,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 训练段 token 总数。
    pub train_tokens: u64,
    /// 留出段目标 token 总数（每章去掉首个 token，与 probe 口径一致）。
    pub holdout_tokens: u64,
    /// token 流文件字节的 sha256。
    pub stream_sha256: String,
}

/// 可接受集合 `C` 的构造口径与汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AcceptableSet {
    /// `built` / `coverage_gap`。
    pub status: String,
    /// 构造方式，固定为 `empirical_ngram_successor_head`。
    pub construction: String,
    /// 使用的最大 n-gram 阶数。
    pub order: usize,
    /// 频率阈值：保留 `p ≥ threshold × p_max` 的后继。
    pub threshold: f64,
    /// 每个位置最多保留的**头部后继数**；观测 token 另计，总数 ≤ `cap + 1`。
    pub cap: usize,
    /// 是否强制包含观测 token（保证 `T*` 在模型词表内存在）。
    pub include_observed: bool,
    /// 参与构造的目标位置数。
    pub n_positions: u64,
    /// 平均集合大小。
    pub mean_set_size: f64,
    /// 最大集合大小。
    pub max_set_size: usize,
    /// 观测 token 被训练集上下文支持的位置比例。
    pub context_support_rate: f64,
    /// 观测 token 在训练集未出现（OOV）的位置比例。
    pub oov_target_rate: f64,
    /// 口径说明：C 是数据定义的可接受集合，不是人工语义可接受集。
    pub note: String,
}

/// 一个分辨率档位的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajRung {
    /// 档位 id：`R0`–`R5`。
    pub rung: String,
    /// 统计量名。
    pub statistic: String,
    /// 档位轴：`token` / `support` / `segment` / `semantic` / `morphology` / `factual`。
    pub axis: String,
    /// `measured` / `proxy` / `missing` / `dropped`。
    pub status: String,
    /// 读数来源：`stream` / `probe_holdout_hits` / `none`。
    pub source: String,
    /// 参与统计的位置数；R2 为章数。
    pub n_positions: u64,
    /// 理想值；归一化后固定为 1。
    pub ideal_value: f64,
    /// 基座 t=0 读数。
    pub base_value: Option<f64>,
    /// `1 − base_value`：到理想轨迹的归一化距离。
    pub distance: Option<f64>,
    /// 基座读数的标准差（按章或按位置）。
    pub sd: Option<f64>,
    /// `distance / sd`；标准差为 0 时为 null。
    pub separation: Option<f64>,
    /// 该档是否能区分基座与理想；缺测量时为 null。
    pub discriminates: Option<bool>,
    /// 基座读数的章节 bootstrap 90% 区间。
    pub bootstrap: Option<[f64; 2]>,
    /// 缺失的测量项。
    pub missing_measurements: Vec<String>,
    /// 口径与限制。
    pub note: String,
}

/// 档位校准汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajCalibration {
    /// 判别方法。
    pub method: String,
    /// 最小效应量阈值。
    pub min_separation: f64,
    /// `measured` 档数。
    pub measured: usize,
    /// `proxy` 档数。
    pub proxy: usize,
    /// 判别力不足而被删掉的档数。
    pub dropped: usize,
    /// 缺测量的档数。
    pub missing: usize,
    /// 口径说明。
    pub note: String,
}

/// 冻结 manifest。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajManifest {
    /// 可接受集合阶数。
    pub order: usize,
    /// 可接受集合频率阈值。
    pub threshold: f64,
    /// 可接受集合容量上限。
    pub cap: usize,
    /// 是否强制包含观测 token。
    pub include_observed: bool,
    /// 档位判别的最小效应量。
    pub min_separation: f64,
    /// bootstrap 重采样次数。
    pub bootstrap_resamples: usize,
    /// bootstrap 固定 seed。
    pub bootstrap_seed: u64,
    /// 流哈希。
    pub stream_sha256: String,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 同输入可复算。
    pub recomputable: bool,
}

/// 完整理想轨迹产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealTrajectoryArtifact {
    /// schema 标识。
    pub schema: String,
    /// 元信息。
    pub meta: TrajMeta,
    /// 基座引用。
    pub base: TrajBase,
    /// 语料引用。
    pub corpus: TrajCorpus,
    /// 冻结声明。
    pub frozen: FrozenRef,
    /// 可接受集合。
    pub acceptable: AcceptableSet,
    /// 档位读数。
    pub rungs: Vec<TrajRung>,
    /// 档位校准。
    pub calibration: TrajCalibration,
    /// 冻结 manifest。
    pub manifest: TrajManifest,
    /// 内容摘要；忽略 `meta.created_at`、`digest` 与 `frozen.manifest_digest`。
    pub digest: String,
}

impl IdealTrajectoryArtifact {
    /// 按 id 取档位读数（`R0`–`R5`）。
    pub fn rung(&self, rung: &str) -> Option<&TrajRung> {
        self.rungs.iter().find(|entry| entry.rung == rung)
    }
}

/// 重新计算内容摘要。
///
/// 与 `atlas.ideal/1` 同一规则：直接序列化结构体，清空创建时间、内容摘要与
/// manifest 摘要后再哈希，保证同输入跨进程/跨写盘可复算。
pub fn content_digest(artifact: &IdealTrajectoryArtifact) -> String {
    let mut normalized = artifact.clone();
    normalized.meta.created_at.clear();
    normalized.digest.clear();
    normalized.frozen.manifest_digest.clear();
    let bytes = serde_json::to_vec(&normalized).expect("IdealTrajectoryArtifact 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}

/// 冻结 manifest 自身的摘要。
pub fn manifest_digest(artifact: &IdealTrajectoryArtifact) -> String {
    let bytes = serde_json::to_vec(&artifact.manifest).expect("TrajManifest 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}
