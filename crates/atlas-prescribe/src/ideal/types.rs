//! `atlas.ideal/1` 保存训练前的两种理想模型参照。
//!
//! `absolute` 用 n-gram 和 stupid backoff 估计训练集的经验条件分布。
//! `class` 用训练起点的线性化算子子空间近似基座函数类内的最优拟合。
//!
//! 两种值均在训练前确定，供后续比较。缺失的参照记为 `coverage_gap`。
//! `deviance.normalizer` 记录用哪种参照归一化模型的差距。
//!
//! n-gram 参照只为训练集见过的 token 分配概率。报告单列不可达位置，距离平均只对可达位置计算。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 理想模型产物的 schema 标识。
pub const SCHEMA_IDEAL: &str = "atlas.ideal/1";

/// 理想模型的固定阶数上限；覆盖与上下文报告都按 1..=4 阶。
pub const IDEAL_MAX_ORDER: usize = 4;

/// 产物元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealMeta {
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 构造方式；零训练构造固定为 `zero_training`。
    pub construction: String,
    /// Atlas 版本。
    pub atlas_version: String,
}

/// 基座引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealBase {
    /// 模型标识。
    pub model_id: String,
    /// t=0 权重指纹。
    pub weight_hash: String,
    /// 声明产物哈希。
    pub declaration_hash: String,
}

/// 语料与流引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealCorpus {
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
    /// 留出段 token 总数（逐目标 token 数）。
    pub holdout_tokens: u64,
    /// token 流文件字节的 sha256。
    pub stream_sha256: String,
    /// 留出段 tokens / chars；缺失时无法换算 bpc。
    pub tokens_per_char: Option<f64>,
}

/// 冻结声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FrozenRef {
    /// 参照在 t=0 构造。
    pub frozen_at_t0: bool,
    /// 只读；后续训练不得回写。
    pub read_only: bool,
    /// 是否进入训练 loss；理想参照必须为 false。
    pub used_in_loss: bool,
    /// 冻结 manifest 的 sha256（不含创建时间与 digest）。
    pub manifest_digest: String,
}

/// n-gram 绝对上限（经验条件分布）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AbsoluteCeiling {
    /// `available` / `coverage_gap`。
    pub status: String,
    /// 构造方式，固定为 `empirical_ngram`。
    pub construction: String,
    /// 近似标签，固定为 `empirical_ngram`。
    pub approx: String,
    /// n-gram 阶数。
    pub order: usize,
    /// 平滑口径。
    pub smoothing: String,
    /// 留出段微平均 NLL / token（nats）。
    pub nll_per_token: f64,
    /// 留出段按章再平均 NLL / token（nats）；与 probe 的 macro 口径对齐。
    pub macro_nll_per_token: f64,
    /// 基座 t=0 的 macro NLL；没有 probe 时为 null。
    pub baseline_nll: Option<f64>,
    /// 该构造是否真的低于基座（是才配叫上限）；无 probe 时 null。
    pub is_upper_bound: Option<bool>,
    /// `baseline − nll`（nats/token）；为负说明构造比基座更差，不是上限。
    pub bound_gap_nll: Option<f64>,
    /// 每 token bits；没有 `tokens_per_char` 时为 null。
    pub bpc: Option<f64>,
    /// 对每章 NLL 做 bootstrap 的 90% 区间（nats/token）。
    pub bootstrap: [f64; 2],
    /// 参与评估的留出 token 数。
    pub n_tokens: u64,
    /// 逐章目标 token 数。
    pub per_chapter_tokens: Vec<u64>,
    /// 逐章平均 NLL（nats/token）。
    pub per_chapter_nll: Vec<f64>,
    /// 在见词表上归一化后的 top-1 命中率（近似）。
    pub top1_hit: f64,
    /// 在见词表上归一化后的 top-5 命中率（近似）。
    pub top5_hit: f64,
    /// 口径说明。
    pub note: String,
}

/// 类内上限（线性化算子子空间近似）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClassCeiling {
    /// `available` / `coverage_gap`。
    pub status: String,
    /// 构造方式；缺失时为 `missing`。
    pub construction: String,
    /// 近似标签；缺失时为 `none`。
    pub approx: String,
    /// 基座 t=0 的 macro NLL / token（nats）。
    pub baseline_nll: Option<f64>,
    /// 基座 t=0 的 bits/char。
    pub baseline_bpc: Option<f64>,
    /// 线性化可降 loss（nats/token）。
    pub linearized_gain_nll: Option<f64>,
    /// 类内上限 NLL / token（nats）。
    pub class_nll: Option<f64>,
    /// 类内上限 bits/char。
    pub class_bpc: Option<f64>,
    /// 线性化用的秩；全梯度时为 null。
    pub rank: Option<usize>,
    /// 二阶残差；未测量时为 null。
    pub second_order_residual: Option<f64>,
    /// θ* 的实测校验；未测量时为 null。
    pub measured_check: Option<f64>,
    /// 口径与缺失原因。
    pub note: String,
}

/// 偏差与归一化分母。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Deviance {
    /// 基座 t=0 NLL；没有 probe 时为 null。
    pub model_nll: Option<f64>,
    /// `L0 − L*_abs`（nats/token）；绝对容量缺口。
    pub d_model_nll: Option<f64>,
    /// `L0 − L*_class`（nats/token）；类内可学余量。
    pub d_class_nll: Option<f64>,
    /// 归一化分母来源：`class` / `absolute_fallback` / `missing`。
    pub normalizer: String,
    /// 归一化分母的 NLL（nats/token）。
    pub normalizer_nll: Option<f64>,
    /// 归一化分母的 bits/char。
    pub normalizer_bpc: Option<f64>,
    /// 类内可学余量（bits/char）。
    pub headroom_class_bpc: Option<f64>,
    /// 口径说明。
    pub note: String,
}

/// 一个分层读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Stratum {
    /// 分层名。
    pub name: String,
    /// 位置数。
    pub n_positions: u64,
    /// 目标 token 在训练集出现过的比例。
    pub target_seen_rate: f64,
    /// 4-gram 覆盖率（只在有足够左上下文的位置上计）。
    pub coverage4: f64,
    /// 平均 NLL（nats/token）。
    pub nll_per_token: f64,
    /// top-1 命中率。
    pub top1_hit: f64,
}

/// 不可达位置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnreachablePosition {
    /// 章号（留出段内从 0 起）。
    pub chapter: usize,
    /// 章内位置。
    pub position: usize,
    /// 目标 token id。
    pub token_id: u32,
}

/// 可达性与覆盖报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReachabilityReport {
    /// 参与统计的目标 token 数。
    pub n_positions: u64,
    /// 目标 token 在训练集出现过的比例。
    pub target_seen_rate: f64,
    /// 不可达位置数（目标 token 未在训练集出现）。
    pub unreachable_count: u64,
    /// 不可达率。
    pub unreachable_rate: f64,
    /// 1..=4 阶留出 n-gram 覆盖率，key 为阶数字符串。
    pub context_coverage: BTreeMap<String, f64>,
    /// 目标 token 见过、但 bigram 未见的位置比例。
    pub low_context_rate: f64,
    /// 按章内位置分层：`recent64` / `body`。
    pub by_segment: Vec<Stratum>,
    /// 按目标 token 训练频次分层。
    pub by_frequency: Vec<Stratum>,
    /// 按预测熵四分位分层（见词表归一化的近似熵）。
    pub by_entropy_quartile: Vec<Stratum>,
    /// 不可达位置清单（最多 [`LISTED_UNREACHABLE_CAP`] 条）。
    pub unreachable_positions: Vec<UnreachablePosition>,
    /// 清单上限。
    pub listed_unreachable_cap: usize,
    /// 口径说明。
    pub note: String,
}

/// 不可达位置清单上限。
pub const LISTED_UNREACHABLE_CAP: usize = 64;

/// 按照 TRAINING_PLAN §3.2 记录的零训练构造状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConstructionRecord {
    /// 构造 id。
    pub id: String,
    /// `built` / `missing`。
    pub status: String,
    /// 是否零训练。
    pub zero_training: bool,
    /// 说明。
    pub note: String,
}

/// 冻结 manifest。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealManifest {
    /// n-gram 阶数。
    pub order: usize,
    /// 平滑口径。
    pub smoothing: String,
    /// stupid backoff 折扣。
    pub discount: f64,
    /// unigram 加性平滑。
    pub add_smoothing: f64,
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

/// 完整理想模型产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealArtifact {
    /// schema 标识。
    pub schema: String,
    /// 元信息。
    pub meta: IdealMeta,
    /// 基座引用。
    pub base: IdealBase,
    /// 语料引用。
    pub corpus: IdealCorpus,
    /// 冻结声明。
    pub frozen: FrozenRef,
    /// 绝对上限。
    pub absolute: AbsoluteCeiling,
    /// 类内上限。
    pub class: ClassCeiling,
    /// 偏差与归一化分母。
    pub deviance: Deviance,
    /// 可达性。
    pub reachability: ReachabilityReport,
    /// 构造清单。
    pub constructions: Vec<ConstructionRecord>,
    /// 冻结 manifest。
    pub manifest: IdealManifest,
    /// 内容摘要；忽略 `meta.created_at` 与本字段，同输入可复算。
    pub digest: String,
}

/// 重新计算内容摘要。
///
/// 直接对结构体序列化，不用 `serde_json::Value` 中转：Value 的 map 表示与
/// 结构体字段顺序可能不同，先 `to_value` 再哈希会让「写盘后再校验」得到
/// 另一个字节串。这里清空 `meta.created_at` 与 `digest` 后再哈希，保证
/// 同输入、跨进程、跨写盘都可复算。
pub fn content_digest(artifact: &IdealArtifact) -> String {
    let mut normalized = artifact.clone();
    normalized.meta.created_at.clear();
    normalized.digest.clear();
    normalized.frozen.manifest_digest.clear();
    let bytes = serde_json::to_vec(&normalized).expect("IdealArtifact 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}

/// 冻结 manifest 自身的摘要；不含任何模型状态。
pub fn manifest_digest(artifact: &IdealArtifact) -> String {
    let bytes = serde_json::to_vec(&artifact.manifest).expect("IdealManifest 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}
