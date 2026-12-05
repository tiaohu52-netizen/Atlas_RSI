//! 语料画像的类型与组装。
//!
//! 画像是 Stage 1 的唯一产物：它把 token 统计、n-gram 覆盖/重复率、
//! 零训练 cross-entropy 上限和章节结构固定成一个 JSON（schema
//! `atlas.corpus_profile/1`），后续筛选与校准都读它。
//!
//! 所有口径都在这里显式写死：训练/留出的切分由调用方给出，留出 token
//! 比例用 holdout 段计算，n-gram 覆盖与重复率固定报告 1..=4 阶，
//! cross-entropy 上限使用调用方指定的阶数。这样同一个流与参数总能得到
//! 同一份画像，便于把训练结果与画像基线对齐。

use std::collections::{BTreeMap, HashMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::f64::consts::LN_2;

use crate::ngram::{build_model, coverage, evaluate, self_repeat};
use crate::probe::ProbeArtifact;
use crate::stats::{bootstrap_mean_interval, mean, quantile};
use crate::stream::TokenStream;

/// 语料画像的 schema 标识。
pub const SCHEMA_CORPUS_PROFILE: &str = "atlas.corpus_profile/1";

/// 覆盖与重复率固定报告的阶数；即使 `ngram_order < 4` 也报告完整四阶，
/// 这样不同处方的画像可以直接按同名列比较。
const NGRAM_ORDERS: [usize; 4] = [1, 2, 3, 4];

/// 画像里保留的高频 token 数。
const TOP_K: usize = 16;

/// 短章节阈值（token 数）；严格小于该值才计为短章节。
const SHORT_CHAPTER_TOKENS: usize = 64;

/// bootstrap 的固定 seed，保证画像区间可复现。
const BOOTSTRAP_SEED: u64 = 0x4154_4C41;

/// 一个 token 的计数。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TokenCount {
    /// token id。
    pub id: u32,
    /// 出现次数。
    pub count: u64,
}

/// 分词器信息。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TokenizerInfo {
    /// 分词器标识（例如 HF 仓库名或本地指纹名）。
    pub id: String,
    /// 词表大小；与流头部声明一致。
    pub vocab_size: usize,
}

/// 语料来源信息。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SourceInfo {
    /// 源文件路径（Python 侧写流时的输入）。
    pub path: String,
    /// 源文件指纹（由调用方计算，通常是 sha256）。
    pub fingerprint: String,
    /// 切分前的章节总数。
    pub n_chapters_total: usize,
}

/// 训练 / 留出切分的计数。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SplitInfo {
    /// 训练章节数。
    pub train_chapters: usize,
    /// 留出章节数。
    pub holdout_chapters: usize,
    /// 训练段 token 总数。
    pub train_tokens: u64,
    /// 留出段 token 总数。
    pub holdout_tokens: u64,
    /// 训练段字符数（调用方提供）。
    pub train_chars: u64,
    /// 留出段字符数（调用方提供）。
    pub holdout_chars: u64,
    /// 留出段 token/字符比，= holdout_tokens / holdout_chars。
    pub tokens_per_char: f64,
}

/// token 级统计，全部在训练段上计算（`holdout_unseen_rate` 除外）。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TokenStats {
    /// 不同 token 数（type 数）。
    pub n_unique: u64,
    /// 只出现一次的 token 占不同 token 的比例。
    pub hapax_ratio: f64,
    /// 训练段 unigram 经验熵（bit）。
    pub unigram_entropy_bits: f64,
    /// 训练段 bigram 条件熵 H(next|prev)（bit）；无 bigram 时为 0。
    pub bigram_conditional_entropy_bits: f64,
    /// 留出段不同 token 中训练段从未出现的比例。
    pub holdout_unseen_rate: f64,
    /// 训练段最高频 token，按 count 降序、id 升序，最多 [`TOP_K`] 个。
    pub top_tokens: Vec<TokenCount>,
}

/// 零训练 n-gram 的 cross-entropy 上限。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NgramCeiling {
    /// 评估用的 n-gram 阶数。
    pub order: usize,
    /// 平滑口径标识，固定为 `stupid_backoff_d0.4_add0.1`。
    pub smoothing: String,
    /// 留出段的微平均 NLL / token（自然对数）。
    pub nll_per_token: f64,
    /// 每字符 bits，= nll_per_token × tokens_per_char / ln2。
    pub bpc: f64,
    /// 对每章 NLL 做 bootstrap 得到的均值 90% 区间 `[q05, q95]`。
    pub bootstrap: [f64; 2],
    /// 参与评估的留出 token 数。
    pub n_tokens: u64,
}

/// n-gram 覆盖与重复率。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct NgramProfile {
    /// 报告覆盖/重复率的阶数，固定 1..=4。
    pub orders: Vec<usize>,
    /// 留出集 n-gram 覆盖率，key 为阶数的十进制字符串。
    pub coverage: BTreeMap<String, f64>,
    /// 训练集 n-gram 自重复率，key 为阶数的十进制字符串。
    pub self_repeat: BTreeMap<String, f64>,
    /// 零训练 cross-entropy 上限。
    pub ceiling: NgramCeiling,
    /// 留出段每章的平均 NLL（自然对数，与 `ceiling.nll_per_token` 同口径）。
    pub holdout_per_chapter_nll: Vec<f64>,
}

/// 章节结构统计（训练段）。
///
/// 训练段为空（没有章节）时四个统计量**未测**：缺省，不是 0。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct StructureStats {
    /// 章节平均 token 数；训练段为空时缺省（未测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tokens: Option<f64>,
    /// 章节 token 数中位数；训练段为空时缺省（未测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50_tokens: Option<f64>,
    /// 章节 token 数 P90；训练段为空时缺省（未测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p90_tokens: Option<f64>,
    /// 长度小于 64 token 的章节比例；训练段为空时缺省（未测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_ratio: Option<f64>,
}

/// 完整语料画像。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CorpusProfile {
    /// schema 标识，固定为 [`SCHEMA_CORPUS_PROFILE`]。
    pub schema: String,
    /// 语料标识。
    pub corpus_id: String,
    /// 目标模型标识。
    pub model_id: String,
    /// 分词器信息。
    pub tokenizer: TokenizerInfo,
    /// 语料来源信息。
    pub source: SourceInfo,
    /// 训练 / 留出切分计数。
    pub split: SplitInfo,
    /// token 级统计。
    pub tokens: TokenStats,
    /// n-gram 统计与零训练上限。
    pub ngram: NgramProfile,
    /// 章节结构统计。
    pub structure: StructureStats,
    /// 画像指纹，等于 token 流文件的 sha256。
    pub fingerprint: String,
}

/// `atlas.profile_request/1` 的 schema 标识。
pub const SCHEMA_PROFILE_REQUEST: &str = "atlas.profile_request/1";

/// 组装画像的调用方参数（`atlas.profile_request/1`）。
///
/// 身份从 `probe` 取（与 CLI 同口径）；`chapters_total` 省略时用探针声明的
/// `n_chapters_total`。阶数与 bootstrap 次数必须为正。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ProfileRequest {
    /// t=0 探针：语料身份、切分与字符数都在里面。
    pub probe: ProbeArtifact,
    /// n-gram 阶数；必须 > 0。
    pub ngram_order: usize,
    /// bootstrap 重采样次数；必须 > 0。
    pub bootstrap_resamples: usize,
    /// 切分前的章节总数；省略时用 `probe.corpus.n_chapters_total`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapters_total: Option<usize>,
}

/// 从请求里解出的扁平身份（`ProfileInput` 的形态）。
#[derive(Debug)]
pub struct ProfileBinding {
    /// 语料标识。
    pub corpus_id: String,
    /// 目标模型标识。
    pub model_id: String,
    /// 分词器标识。
    pub tokenizer_id: String,
    /// 源文件路径。
    pub source_path: String,
    /// 源文件指纹。
    pub source_fingerprint: String,
    /// 切分前的章节总数。
    pub n_chapters_total: usize,
    /// 训练章节数。
    pub train_chapters: usize,
    /// 留出章节数。
    pub holdout_chapters: usize,
    /// 训练段字符数。
    pub train_chars: u64,
    /// 留出段字符数。
    pub holdout_chars: u64,
}

impl ProfileRequest {
    /// 解出身份；阶数与 bootstrap 次数必须为正。
    pub fn resolve(&self) -> Result<ProfileBinding, String> {
        if self.ngram_order == 0 {
            return Err("n-gram 阶数必须 > 0".to_string());
        }
        if self.bootstrap_resamples == 0 {
            return Err("bootstrap 重采样次数必须 > 0".to_string());
        }
        Ok(ProfileBinding {
            corpus_id: self.probe.corpus.id.clone(),
            model_id: self.probe.model.id.clone(),
            tokenizer_id: self.probe.tokenizer.id.clone(),
            source_path: self.probe.corpus.path.clone(),
            source_fingerprint: self.probe.corpus.fingerprint.clone(),
            n_chapters_total: self.chapters_total.unwrap_or(self.probe.corpus.n_chapters_total),
            train_chapters: self.probe.corpus.train_chapters,
            holdout_chapters: self.probe.corpus.holdout_chapters,
            train_chars: self.probe.corpus.train_chars,
            holdout_chars: self.probe.corpus.holdout_chars,
        })
    }
}

/// 组装画像所需的调用方参数。
///
/// 字符数由 Python 侧统计后传入（Rust 不重新解码文本），其余计数从流内计算。
#[derive(Debug, Clone)]
pub struct ProfileInput<'a> {
    /// 语料标识。
    pub corpus_id: &'a str,
    /// 目标模型标识。
    pub model_id: &'a str,
    /// 分词器标识。
    pub tokenizer_id: &'a str,
    /// 源文件路径。
    pub source_path: &'a str,
    /// 源文件指纹。
    pub source_fingerprint: &'a str,
    /// 切分前的章节总数。
    pub n_chapters_total: usize,
    /// 训练章节数（从第 0 章开始）。
    pub train_chapters: usize,
    /// 留出章节数（紧接训练段）。
    pub holdout_chapters: usize,
    /// 训练段字符数。
    pub train_chars: u64,
    /// 留出段字符数；为 0 时无法计算 `tokens_per_char`。
    pub holdout_chars: u64,
    /// cross-entropy 上限使用的 n-gram 阶数。
    pub ngram_order: usize,
    /// 每章 NLL 均值区间的 bootstrap 重采样次数。
    pub bootstrap_resamples: usize,
}

/// 画像组装的失败原因。
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// 训练段 + 留出段超出流中实际章节数。
    #[error("切分越界：训练 {train} + 留出 {holdout} 超过总章节 {total}")]
    SplitOutOfRange {
        /// 请求的训练章节数。
        train: usize,
        /// 请求的留出章节数。
        holdout: usize,
        /// 流中实际章节数。
        total: usize,
    },
    /// 留出字符数为 0，`tokens_per_char` 无定义。
    #[error("holdout_chars 为 0，无法计算 tokens_per_char")]
    ZeroHoldoutChars,
    /// 画像缺少必需阶数的 n-gram 实测统计（缺失不是 0，不得补零伪造语料测量）。
    #[error("ngram_{statistic}_missing: 画像缺阶数 {order} 的实测统计（缺失不是 0）")]
    MissingNgramStatistic {
        /// 统计名（coverage / self_repeat）。
        statistic: String,
        /// 阶数。
        order: String,
    },
}

/// 根据 token 流与调用方参数组装画像。
pub fn build_profile(
    stream: &TokenStream,
    input: &ProfileInput<'_>,
) -> Result<CorpusProfile, ProfileError> {
    let total = stream.chapters.len();
    let end = input.train_chapters.saturating_add(input.holdout_chapters);
    if end > total {
        return Err(ProfileError::SplitOutOfRange {
            train: input.train_chapters,
            holdout: input.holdout_chapters,
            total,
        });
    }
    if input.holdout_chars == 0 {
        return Err(ProfileError::ZeroHoldoutChars);
    }

    let train = &stream.chapters[..input.train_chapters];
    let holdout = &stream.chapters[input.train_chapters..end];
    let train_tokens: u64 = train.iter().map(|c| c.len() as u64).sum();
    let holdout_tokens: u64 = holdout.iter().map(|c| c.len() as u64).sum();
    let tokens_per_char = holdout_tokens as f64 / input.holdout_chars as f64;

    let mut counts: HashMap<u32, u64> = HashMap::new();
    for chapter in train {
        for &id in chapter {
            *counts.entry(id).or_insert(0) += 1;
        }
    }
    let n_unique = counts.len() as u64;
    let hapax = counts.values().filter(|&&c| c == 1).count() as u64;
    let hapax_ratio = if n_unique == 0 {
        0.0
    } else {
        hapax as f64 / n_unique as f64
    };

    let mut top: Vec<TokenCount> = counts
        .iter()
        .map(|(&id, &count)| TokenCount { id, count })
        .collect();
    top.sort_by(|a, b| b.count.cmp(&a.count).then(a.id.cmp(&b.id)));
    top.truncate(TOP_K);

    let holdout_distinct: HashSet<u32> = holdout.iter().flatten().copied().collect();
    let unseen = holdout_distinct
        .iter()
        .filter(|&&id| !counts.contains_key(&id))
        .count() as u64;
    let holdout_unseen_rate = if holdout_distinct.is_empty() {
        0.0
    } else {
        unseen as f64 / holdout_distinct.len() as f64
    };

    let mut cov = BTreeMap::new();
    let mut repeat = BTreeMap::new();
    for order in NGRAM_ORDERS {
        let key = order.to_string();
        cov.insert(key.clone(), coverage(train, holdout, order));
        repeat.insert(key, self_repeat(train, order));
    }

    let model = build_model(train, input.ngram_order);
    let eval = evaluate(&model, holdout, stream.vocab_size);
    let bootstrap = if eval.per_chapter_nll.is_empty() {
        [0.0, 0.0]
    } else {
        bootstrap_mean_interval(
            &eval.per_chapter_nll,
            input.bootstrap_resamples,
            BOOTSTRAP_SEED,
        )
    };

    let structure = structure_stats(train);

    Ok(CorpusProfile {
        schema: SCHEMA_CORPUS_PROFILE.to_string(),
        corpus_id: input.corpus_id.to_string(),
        model_id: input.model_id.to_string(),
        tokenizer: TokenizerInfo {
            id: input.tokenizer_id.to_string(),
            vocab_size: stream.vocab_size,
        },
        source: SourceInfo {
            path: input.source_path.to_string(),
            fingerprint: input.source_fingerprint.to_string(),
            n_chapters_total: input.n_chapters_total,
        },
        split: SplitInfo {
            train_chapters: input.train_chapters,
            holdout_chapters: input.holdout_chapters,
            train_tokens,
            holdout_tokens,
            train_chars: input.train_chars,
            holdout_chars: input.holdout_chars,
            tokens_per_char,
        },
        tokens: TokenStats {
            n_unique,
            hapax_ratio,
            unigram_entropy_bits: unigram_entropy_bits(&counts, train_tokens),
            bigram_conditional_entropy_bits: bigram_conditional_entropy_bits(train),
            holdout_unseen_rate,
            top_tokens: top,
        },
        ngram: NgramProfile {
            orders: NGRAM_ORDERS.to_vec(),
            coverage: cov,
            self_repeat: repeat,
            ceiling: NgramCeiling {
                order: input.ngram_order,
                smoothing: "stupid_backoff_d0.4_add0.1".to_string(),
                nll_per_token: eval.nll_per_token,
                bpc: eval.nll_per_token * tokens_per_char / LN_2,
                bootstrap,
                n_tokens: eval.n_tokens,
            },
            holdout_per_chapter_nll: eval.per_chapter_nll,
        },
        structure,
        fingerprint: stream.sha256.clone(),
    })
}

fn unigram_entropy_bits(counts: &HashMap<u32, u64>, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut h = 0.0;
    for &c in counts.values() {
        let p = c as f64 / total as f64;
        h -= p * p.ln();
    }
    h / LN_2
}

fn bigram_conditional_entropy_bits(chapters: &[Vec<u32>]) -> f64 {
    let mut bigrams: HashMap<(u32, u32), u64> = HashMap::new();
    let mut prev: HashMap<u32, u64> = HashMap::new();
    let mut total = 0u64;
    for chapter in chapters {
        for window in chapter.windows(2) {
            *bigrams.entry((window[0], window[1])).or_insert(0) += 1;
            *prev.entry(window[0]).or_insert(0) += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let mut h_bigram = 0.0;
    for &c in bigrams.values() {
        let p = c as f64 / total as f64;
        h_bigram -= p * p.ln();
    }
    let mut h_prev = 0.0;
    for &c in prev.values() {
        let p = c as f64 / total as f64;
        h_prev -= p * p.ln();
    }
    // 理论上 H(bigram) ≥ H(prev)，浮点误差可能给出极小负值，截到 0。
    ((h_bigram - h_prev) / LN_2).max(0.0)
}

fn structure_stats(train: &[Vec<u32>]) -> StructureStats {
    let lens: Vec<f64> = train.iter().map(|c| c.len() as f64).collect();
    if lens.is_empty() {
        // 空语料：章节结构统计**未测**（不是「0 token 的文档」）。
        return StructureStats {
            mean_tokens: None,
            p50_tokens: None,
            p90_tokens: None,
            short_ratio: None,
        };
    }
    let short = lens
        .iter()
        .filter(|&&l| l < SHORT_CHAPTER_TOKENS as f64)
        .count() as f64
        / lens.len() as f64;
    StructureStats {
        mean_tokens: Some(mean(&lens)),
        p50_tokens: Some(quantile(&lens, 0.5)),
        p90_tokens: Some(quantile(&lens, 0.9)),
        short_ratio: Some(short),
    }
}
