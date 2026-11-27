//! atlas-tokens —— 词表 / token 流的高吞吐统计。
//!
//! 输入是 u32 token 流（训练章、留出章各一段），输出词频、覆盖率、OOV、
//! hapax 与 n-gram 重复率。这些量只依赖 token id，属于纯计数，
//! 放在 Rust 侧做可以避免把整段语料搬进 Python 对象。
//!
//! 依赖纪律：serde / serde_json / thiserror，不碰 torch。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// 端口契约的 JSON Schema 生成（只有契约注册表需要，见 Cargo.toml 的 `schema`）。
#[cfg(feature = "schema")]
pub mod schema;

/// Tokenizer artifact 元数据统计、集合比较与样本计数估算。
pub mod tokenizer;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// 本 crate 产物的 schema 标识。
pub const SCHEMA_COVERAGE: &str = "atlas.tokens.coverage/1";
/// `tokens.coverage` 的 `request` 端口载荷标识（契约是下面的 [`CoverageRequest`]）。
pub const SCHEMA_COVERAGE_INPUT: &str = "atlas.tokens.coverage_input/1";
/// token 流端口载荷标识：一段章序列，每章是 u32 token id 数组。
///
/// 契约就是 [`TokenStreams`] 这个类型本身——端口用 `parse::<TokenStreams>`
/// 反序列化，schema 由同一个类型生成，两者不会各说各话。
pub const SCHEMA_TOKEN_STREAMS: &str = "atlas.token_streams/1";

/// Tokenizer artifact census report schema id。
pub const SCHEMA_TOKENIZER_ARTIFACT_CENSUS: &str = "atlas.tokenizer_artifact_census/1";
/// Tokenizer artifact overlap report schema id。
pub const SCHEMA_TOKENIZER_ARTIFACT_OVERLAP: &str = "atlas.tokenizer_artifact_overlap/1";
/// Tokenizer sample estimate report schema id。
pub const SCHEMA_TOKENIZER_SAMPLE_ESTIMATE: &str = "atlas.tokenizer_sample_estimate/1";
/// Tokenizer artifact census request schema id.
pub const SCHEMA_TOKENIZER_ARTIFACT_CENSUS_INPUT: &str = "atlas.tokenizer_artifact_census_input/1";
/// Tokenizer artifact overlap request schema id.
pub const SCHEMA_TOKENIZER_ARTIFACT_OVERLAP_INPUT: &str = "atlas.tokenizer_artifact_overlap_input/1";
/// Tokenizer sample estimate request schema id.
pub const SCHEMA_TOKENIZER_SAMPLE_ESTIMATE_INPUT: &str = "atlas.tokenizer_sample_estimate_input/1";

/// 一段章化的 u32 token 流（训练流 / 留出流都是这个形状）。
pub type TokenStreams = Vec<Vec<u32>>;

/// `tokens.coverage` 的输入：两段流 + 词表大小 + top-k。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CoverageRequest {
    /// 训练侧章节。
    pub train: TokenStreams,
    /// 留出侧章节。
    pub holdout: TokenStreams,
    /// 声明的词表大小（流里的 id 必须小于它）。
    pub vocab_size: usize,
    /// 高频统计保留前几项。
    pub top_k: usize,
}

/// 统计失败：读流失败 / 流长度不是 4 的倍数 / token id 越界。
#[derive(Debug, thiserror::Error)]
pub enum TokenError {
    /// 文件读写失败。
    #[error("读取 {path} 失败：{source}")]
    Io {
        /// 出问题的路径。
        path: PathBuf,
        /// 底层 IO 错误。
        #[source]
        source: std::io::Error,
    },
    /// little-endian u32 流长度必须能被 4 整除。
    #[error("文件 {path} 长度 {len} 不是 4 的倍数（要求 little-endian u32 流）")]
    BadLength {
        /// 出问题的路径。
        path: PathBuf,
        /// 实际字节数。
        len: usize,
    },
    /// token id 超出词表范围。
    #[error("token id {id} ≥ vocab_size {vocab_size}（流与词表不一致）")]
    OutOfVocab {
        /// 越界的 token id。
        id: u32,
        /// 声明的词表大小。
        vocab_size: usize,
    },
}

/// 一个 token 的计数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TokenCount {
    /// token id。
    pub id: u32,
    /// 出现次数。
    pub count: u64,
}

/// 一个 bigram 的计数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BigramCount {
    /// 前一个 token。
    pub a: u32,
    /// 后一个 token。
    pub b: u32,
    /// 出现次数。
    pub count: u64,
}

/// 单个切分（train / holdout）的统计。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SplitStats {
    /// 输入流（文件）个数；bigram 在文件边界处断开。
    pub files: usize,
    /// token 总数。
    pub n_tokens: u64,
    /// 不同 token 数（type 数）。
    pub n_unique: u64,
    /// 只出现一次的 token 数。
    pub hapax_count: u64,
    /// hapax_count / n_unique（n_unique=0 时为 0）。
    pub hapax_ratio: f64,
    /// bigram 总数（跨文件不连，故 = Σ(len(file)-1)）。
    pub n_bigrams: u64,
    /// 最高频 bigram 占全部 bigram 的比例。
    pub top_bigram_share: f64,
    /// 高频 token（降序，同频按 id 升序）。
    pub top_tokens: Vec<TokenCount>,
    /// 高频 bigram（降序，同频按 a,b 升序）。
    pub top_bigrams: Vec<BigramCount>,
}

/// 训练集 vs 留出集的覆盖比较。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Comparison {
    /// 留出集出现、训练集从未出现的不同 token 数。
    pub holdout_unseen_in_train: u64,
    /// 上述数量 / 留出集不同 token 数（分母为 0 时为 0）。
    pub holdout_unseen_rate: f64,
}

/// 完整覆盖报告。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CoverageReport {
    /// schema 标识。
    pub schema: String,
    /// 词表大小。
    pub vocab_size: usize,
    /// top-k 的 k。
    pub top_k: usize,
    /// 训练流统计。
    pub train: SplitStats,
    /// 留出流统计。
    pub holdout: SplitStats,
    /// 覆盖比较。
    pub comparison: Comparison,
}

/// 读 little-endian u32 流。
pub fn read_u32_le(path: impl AsRef<Path>) -> Result<Vec<u32>, TokenError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| TokenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if bytes.len() % 4 != 0 {
        return Err(TokenError::BadLength {
            path: path.to_path_buf(),
            len: bytes.len(),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn check_vocab(streams: &[Vec<u32>], vocab_size: usize) -> Result<(), TokenError> {
    for stream in streams {
        for &id in stream {
            if id as usize >= vocab_size {
                return Err(TokenError::OutOfVocab { id, vocab_size });
            }
        }
    }
    Ok(())
}

/// 单切分统计（文件边界断开 bigram）。
pub fn split_stats(
    streams: &[Vec<u32>],
    vocab_size: usize,
    top_k: usize,
) -> Result<SplitStats, TokenError> {
    check_vocab(streams, vocab_size)?;
    let mut counts = vec![0u64; vocab_size];
    let mut n_tokens: u64 = 0;
    let mut n_bigrams: u64 = 0;
    let mut bigrams: HashMap<(u32, u32), u64> = HashMap::new();
    for stream in streams {
        n_tokens += stream.len() as u64;
        for &id in stream {
            counts[id as usize] += 1;
        }
        for pair in stream.windows(2) {
            *bigrams.entry((pair[0], pair[1])).or_insert(0) += 1;
            n_bigrams += 1;
        }
    }

    let mut n_unique: u64 = 0;
    let mut hapax_count: u64 = 0;
    let mut present: Vec<TokenCount> = Vec::new();
    for (id, &count) in counts.iter().enumerate() {
        if count > 0 {
            n_unique += 1;
            if count == 1 {
                hapax_count += 1;
            }
            present.push(TokenCount {
                id: id as u32,
                count,
            });
        }
    }
    present.sort_by(|x, y| y.count.cmp(&x.count).then(x.id.cmp(&y.id)));
    let top_tokens: Vec<TokenCount> = present.into_iter().take(top_k).collect();

    let mut bigram_vec: Vec<BigramCount> = bigrams
        .into_iter()
        .map(|((a, b), count)| BigramCount { a, b, count })
        .collect();
    bigram_vec.sort_by(|x, y| {
        y.count
            .cmp(&x.count)
            .then(x.a.cmp(&y.a))
            .then(x.b.cmp(&y.b))
    });
    let max_bigram = bigram_vec.first().map(|b| b.count).unwrap_or(0);
    let top_bigram_share = if n_bigrams == 0 {
        0.0
    } else {
        max_bigram as f64 / n_bigrams as f64
    };
    let top_bigrams: Vec<BigramCount> = bigram_vec.into_iter().take(top_k).collect();

    Ok(SplitStats {
        files: streams.len(),
        n_tokens,
        n_unique,
        hapax_count,
        hapax_ratio: if n_unique == 0 {
            0.0
        } else {
            hapax_count as f64 / n_unique as f64
        },
        n_bigrams,
        top_bigram_share,
        top_tokens,
        top_bigrams,
    })
}

/// 训练 / 留出覆盖报告。
pub fn coverage(
    train: &[Vec<u32>],
    holdout: &[Vec<u32>],
    vocab_size: usize,
    top_k: usize,
) -> Result<CoverageReport, TokenError> {
    check_vocab(train, vocab_size)?;
    check_vocab(holdout, vocab_size)?;
    let mut train_counts = vec![0u64; vocab_size];
    for stream in train {
        for &id in stream {
            train_counts[id as usize] += 1;
        }
    }
    let mut holdout_present = vec![false; vocab_size];
    for stream in holdout {
        for &id in stream {
            holdout_present[id as usize] = true;
        }
    }
    let mut seen_holdout: u64 = 0;
    let mut unseen: u64 = 0;
    for id in 0..vocab_size {
        if holdout_present[id] {
            seen_holdout += 1;
            if train_counts[id] == 0 {
                unseen += 1;
            }
        }
    }
    let train_stats = split_stats(train, vocab_size, top_k)?;
    let holdout_stats = split_stats(holdout, vocab_size, top_k)?;
    Ok(CoverageReport {
        schema: SCHEMA_COVERAGE.to_string(),
        vocab_size,
        top_k,
        train: train_stats,
        holdout: holdout_stats,
        comparison: Comparison {
            holdout_unseen_in_train: unseen,
            holdout_unseen_rate: if seen_holdout == 0 {
                0.0
            } else {
                unseen as f64 / seen_holdout as f64
            },
        },
    })
}

#[cfg(test)]
mod tests;
