//! `atlas.probe/1` —— 模型侧测量的**只读契约**。
//!
//! Python 探针只负责「跑模型、拿数」；这里定义这些数长什么样，
//! 并由筛选层校验：模型/语料/流三者必须对得上，否则一个画像可能被贴到
//! 另一个模型的测量上，后续所有闸门就都在比错东西。
//!
//! **为什么每章既存 nll/hit 又存逐 token 命中位**：章级均值用来做 bootstrap
//! （区间必须来自重采样，不能手填）；逐 token 命中位用来算连续命中段（R2）
//! 与低频命中（R5）——这两档在章级均值里被平均掉了。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 探针产物的 schema 标识。
pub const SCHEMA_PROBE: &str = "atlas.probe/1";

/// 模型标识与结构摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelInfo {
    /// 模型 spec（如 `hf:/models/gpt2` 或裸路径 `/models/gpt2`；认领靠读工件内容，不靠前缀）。
    pub id: String,
    /// `config.model_type`，用于区分 tokenizer/架构家族。
    pub family: String,
    /// 参数量。
    pub n_params: u64,
    /// transformer 层数。
    pub n_layers: usize,
    /// 词表大小。
    pub vocab_size: usize,
    /// 声明层给出的权重指纹（短哈希）。
    pub weight_hash: String,
    /// 模型清单（`atlas.model_manifest/1`）的 sha256。
    ///
    /// 这份产物历史上曾挂 `atlas.declaration/1` / `/2`（自测量声明的版本号），
    /// 2026-11-02 起有自己的契约类型 `atlas_core::ModelManifest`；锚点里存的值按
    /// 产物当时的实际字节哈希，与它挂哪个 id 无关。
    pub declaration_hash: String,
    /// 低秩目标模块实际覆盖的角色。
    pub targetable_roles: Vec<String>,
}

/// 探针侧的语料与 token 流定位。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeCorpus {
    /// 语料名（与训练矩阵一致，如 `commonsense_hellaswag`）。
    pub id: String,
    /// 原始章级文本 JSON 的路径。
    pub path: String,
    /// 原始语料文件字节的 sha256（`sha256:<hex>`）。
    pub fingerprint: String,
    /// token 流路径（相对工作区或绝对路径）。
    pub stream: String,
    /// token 流文件字节的 sha256（小写 hex）。
    pub stream_sha256: String,
    /// 流里的章节数（train + holdout，已按最小长度过滤）。
    pub n_chapters: usize,
    /// 原始语料文件里的章节总数（未过滤）。
    pub n_chapters_total: usize,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 每章截断的 token 数。
    pub seq_len: usize,
    /// 训练段 token 总数。
    pub train_tokens: u64,
    /// 留出段 token 总数。
    pub holdout_tokens: u64,
    /// 训练段字符数（解码后）。
    pub train_chars: u64,
    /// 留出段字符数（解码后）。
    pub holdout_chars: u64,
    /// 留出段 tokens / chars。
    pub tokens_per_char: f64,
}

/// 单章评测读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChapterEval {
    /// 该章目标 token 的平均 NLL（nats）。
    pub nll: f64,
    /// 该章目标 token 的 top-1 命中率。
    pub hit: f64,
    /// 该章参与统计的目标 token 数（= 截断后长度 - 1）。
    pub n_tokens: u64,
    /// 该章截断后 token 解码的字符数。
    pub n_chars: u64,
}

/// baseline 评测汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvalSummary {
    /// 16 章 NLL 的再平均（macro by chapter），与训练脚本口径一致。
    pub baseline_nll: f64,
    /// `baseline_nll × tokens_per_char / ln 2`。
    pub baseline_bpc: f64,
    /// 16 章 hit 的再平均。
    pub baseline_hit: f64,
    /// 留出段目标 token 总数。
    pub n_tokens: u64,
    /// 聚合口径；M1 固定为 `macro_by_chapter`。
    pub aggregation: String,
    /// 逐章读数。
    pub per_chapter: Vec<ChapterEval>,
    /// 逐目标 token 的命中位，按章顺序拼接（`0`/`1`）。
    pub holdout_hits: String,
    /// 逐 k 的累积集合命中位（`k=1..=K`；每串与 `holdout_hits` 同长同序）。
    ///
    /// 第 k 行表示「观测 token 位于模型 top-k 候选集」；k=1 必须等于
    /// `holdout_hits`。缺测时为 null，消费方必须显式回退到 top-1，不得补造。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_hits_at_k: Option<Vec<String>>,
}

/// 单个估计值 + 90% 区间。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Estimate {
    /// 点估计。
    pub value: f64,
    /// `[q05, q95]`。
    pub interval: [f64; 2],
}

/// 逐层梯度响应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerGradient {
    /// 层号（从模型名解析；解析不到时用序号）。
    pub layer: usize,
    /// 跨 batch 的平均梯度范数。
    pub grad_norm: f64,
    /// `mean / std`（std=0 时用 1e-12 兜底）。
    pub snr: f64,
}

/// 单个候选目标模块的梯度几何。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModuleGradient {
    /// 模块全名。
    pub name: String,
    /// 层号。
    pub layer: usize,
    /// 角色（`attention-like` / `mlp-like`）。
    pub kind: String,
    /// 是否属于候选算子（低秩）的目标集合。
    pub target: bool,
    /// 平均梯度的 Frobenius 范数。
    pub grad_norm: f64,
    /// 平均梯度矩阵的前 `r` 个奇异值能量占比。
    pub rank_energy: f64,
    /// 同秩随机正交子空间的能量占比（多 seed 均值）。
    pub null_energy: f64,
    /// 对角 Fisher 近似的均值（审计用；闸门用 HVP 曲率）。
    pub fisher_mean: f64,
}

/// 梯度测量汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GradientSummary {
    /// 实际参与的 batch 数。
    pub n_batches: usize,
    /// 低秩算子的秩。
    pub rank: usize,
    /// 随机 null 子空间的 seed 数。
    pub null_seeds: usize,
    /// 跨 batch 的平均总梯度范数。
    pub total_norm: f64,
    /// 总梯度范数的 `mean / std`。
    pub snr: f64,
    /// 按角色汇总的 t=0 梯度平方和；分母用所有非 lm_head 角色。
    pub role_energy: BTreeMap<String, f64>,
    /// 逐层响应。
    pub layers: Vec<LayerGradient>,
    /// 逐模块响应。
    pub modules: Vec<ModuleGradient>,
    /// rank-r 子空间的线性化可降 loss（每 token，nats）＝ headroom。
    pub linearized_gain: Estimate,
    /// 全梯度方向的线性化可降 loss（每 token，nats）；与上者之差＝秩截断 tax。
    pub full_gain: Estimate,
    /// 同秩随机子空间的线性化 gain（每 token，nats）。
    pub null_gain: Estimate,
}

/// tokenizer 摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeTokenizer {
    /// tokenizer 标识。
    pub id: String,
    /// EOS id（没有则 null）。
    pub eos_id: Option<u32>,
}

/// 完整探针产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeArtifact {
    /// schema 标识。
    pub schema: String,
    /// 模型摘要。
    pub model: ModelInfo,
    /// 语料与流定位。
    pub corpus: ProbeCorpus,
    /// baseline 评测。
    pub eval: EvalSummary,
    /// 梯度几何。
    pub gradient: GradientSummary,
    /// tokenizer 摘要。
    pub tokenizer: ProbeTokenizer,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 产出脚本。
    pub script: String,
}

impl ProbeArtifact {
    /// 校验内部一致性：命中位长度、章节数、split、流哈希非空。
    ///
    /// 这里不重新读流（流哈希由 CLI 在读取时校验），只查自身是否自洽。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_PROBE {
            return Err(format!("schema 应为 {SCHEMA_PROBE}，实际 {}", self.schema));
        }
        if self.corpus.train_chapters + self.corpus.holdout_chapters != self.corpus.n_chapters {
            return Err("train + holdout 章节数 != n_chapters".to_string());
        }
        if self.eval.per_chapter.len() != self.corpus.holdout_chapters {
            return Err(format!(
                "per_chapter 有 {} 章，holdout_chapters={}",
                self.eval.per_chapter.len(),
                self.corpus.holdout_chapters
            ));
        }
        let expected: u64 = self.eval.per_chapter.iter().map(|c| c.n_tokens).sum();
        if expected != self.eval.n_tokens {
            return Err(format!(
                "per_chapter n_tokens 之和 {expected} != eval.n_tokens {}",
                self.eval.n_tokens
            ));
        }
        if self.eval.holdout_hits.len() as u64 != expected {
            return Err(format!(
                "holdout_hits 长度 {} != 目标 token 数 {expected}",
                self.eval.holdout_hits.len()
            ));
        }
        if !self
            .eval
            .holdout_hits
            .bytes()
            .all(|b| b == b'0' || b == b'1')
        {
            return Err("holdout_hits 只能含 0/1".to_string());
        }
        if let Some(rows) = &self.eval.holdout_hits_at_k {
            if rows.len() < 2 {
                return Err(format!(
                    "holdout_hits_at_k 有 {} 档；至少要 k=1 与 k=2",
                    rows.len()
                ));
            }
            if rows[0] != self.eval.holdout_hits {
                return Err("holdout_hits_at_k[0] 必须与 holdout_hits 完全一致".to_string());
            }
            for (ki, bits) in rows.iter().enumerate() {
                if bits.len() as u64 != expected {
                    return Err(format!(
                        "holdout_hits_at_k 第 {} 档长度 {} != 目标 token 数 {expected}",
                        ki + 1,
                        bits.len()
                    ));
                }
                if !bits.bytes().all(|b| b == b'0' || b == b'1') {
                    return Err(format!("holdout_hits_at_k 第 {} 档只能含 0/1", ki + 1));
                }
                if ki > 0 {
                    let prev = &rows[ki - 1];
                    if let Some(pos) = prev
                        .bytes()
                        .zip(bits.bytes())
                        .position(|(p, c)| p == b'1' && c != b'1')
                    {
                        return Err(format!(
                            "holdout_hits_at_k 第 {pos} 位在 k={} 由命中退化为未命中：累积命中必须单调不减",
                            ki + 1
                        ));
                    }
                }
            }
        }
        if self.corpus.tokens_per_char <= 0.0 || !self.corpus.tokens_per_char.is_finite() {
            return Err("tokens_per_char 必须是有限正数".to_string());
        }
        if self.corpus.stream_sha256.trim().is_empty() {
            return Err("stream_sha256 为空".to_string());
        }
        if self.gradient.role_energy.is_empty() || self.model.targetable_roles.is_empty() {
            return Err("gradient.role_energy / targetable_roles 为空：无法计算可达率".to_string());
        }
        Ok(())
    }
}

/// 目标模块的加权秩能量（权重 = 梯度范数平方）。
///
/// 若没有 target 模块或总权重为 0，返回 0：没有可到达的梯度质量，
/// 不能补一个「平均」出来。
pub fn weighted_rank_energy(probe: &ProbeArtifact) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for m in probe.gradient.modules.iter().filter(|m| m.target) {
        let w = m.grad_norm * m.grad_norm;
        num += w * m.rank_energy;
        den += w;
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}
