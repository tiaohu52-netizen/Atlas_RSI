//! stupid backoff n-gram 模型与零训练上限。
//!
//! 这里的模型不是用来生成文本的，而是给语料一个**不训练**的 cross-entropy
//! 基线：如果连 n-gram 都能把留出集压得很低，说明语料高度重复，
//! 后续训练收益要打折扣。因此实现只保留训练集中实际出现的 n-gram 计数，
//! 用按阶回退的解析概率，绝不为 vocab² 开矩阵。
//!
//! 章节边界不 padding：每个位置最多回退到该位置之前真实存在的上下文长度，
//! 章节开头的 `order` 会自动降到 `i+1`。这与训练时按章节切窗口的口径一致。

use std::collections::{HashMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{ADD_SMOOTHING, BACKOFF_DISCOUNT};

/// 留出集 n-gram 评估的 schema 标识。
pub const SCHEMA_NGRAM_EVALUATION: &str = "atlas.ngram_evaluation/1";

/// stupid backoff n-gram 模型。
///
/// 保存 1..=`order` 阶的全部 n-gram 计数（`HashMap<Vec<u32>, u64>`），
/// 因此 `c(ctx)` 可以直接查该上下文自身的计数，无需再求和。
pub struct NgramModel {
    order: usize,
    discount: f64,
    add: f64,
    counts: HashMap<Vec<u32>, u64>,
    unigram_total: u64,
}

/// 一次留出集评估的结果；`atlas.ngram_evaluation/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NgramEval {
    /// **微平均**每 token NLL：总 NLL / 总 token 数（自然对数）。
    pub nll_per_token: f64,
    /// 参与评估的 token 总数。
    pub n_tokens: u64,
    /// 每章的 token 平均 NLL（自然对数）；空章节记 0。
    pub per_chapter_nll: Vec<f64>,
}

/// 在训练章节上建模型；`order` 为 0 时按 1 处理。
pub fn build_model(train: &[Vec<u32>], order: usize) -> NgramModel {
    let order = order.max(1);
    let mut counts: HashMap<Vec<u32>, u64> = HashMap::new();
    let mut unigram_total = 0u64;
    for chapter in train {
        for k in 1..=order {
            if chapter.len() < k {
                continue;
            }
            for window in chapter.windows(k) {
                *counts.entry(window.to_vec()).or_insert(0) += 1;
                if k == 1 {
                    unigram_total += 1;
                }
            }
        }
    }
    NgramModel {
        order,
        discount: BACKOFF_DISCOUNT,
        add: ADD_SMOOTHING,
        counts,
        unigram_total,
    }
}

impl NgramModel {
    /// 解析某个位置 token 的概率。
    ///
    /// 从最长可用上下文（`min(order, i+1)` 阶）向下回退，命中 k 阶时乘
    /// `discount^(order-k)`；一阶也没有计数时用加性平滑兜底，保证概率为正、
    /// NLL 有限。
    pub(crate) fn probability(
        &self,
        chapter: &[u32],
        i: usize,
        token: u32,
        vocab_size: usize,
    ) -> f64 {
        let max_k = self.order.min(i + 1);
        for k in (2..=max_k).rev() {
            let start = i + 1 - k;
            let ctx = &chapter[start..i];
            let mut gram = Vec::with_capacity(k);
            gram.extend_from_slice(ctx);
            gram.push(token);
            let c_gram = self.counts.get(&gram).copied().unwrap_or(0);
            if c_gram == 0 {
                continue;
            }
            let c_ctx = self.counts.get(ctx).copied().unwrap_or(0);
            if c_ctx == 0 {
                continue;
            }
            return (c_gram as f64 / c_ctx as f64) * self.discount.powi((self.order - k) as i32);
        }

        let c_token = self.counts.get(&[token][..]).copied().unwrap_or(0);
        if c_token > 0 && self.unigram_total > 0 {
            (c_token as f64 / self.unigram_total as f64)
                * self.discount.powi((self.order - 1) as i32)
        } else {
            let denom = self.unigram_total as f64 + self.add * vocab_size as f64;
            if denom <= 0.0 {
                1.0
            } else {
                (c_token as f64 + self.add) / denom
            }
        }
    }

    /// 训练集中出现过的 token（unigram 计数 > 0），按 id 升序。
    ///
    /// 理想模型的 top-k/熵只能在**有计数的词表**上归一化：未见 token 只有
    /// 平滑兜底概率，不构成零训练构造的知识。
    pub(crate) fn observed_tokens(&self) -> Vec<u32> {
        let mut tokens: Vec<u32> = self
            .counts
            .keys()
            .filter(|gram| gram.len() == 1)
            .map(|gram| gram[0])
            .collect();
        tokens.sort_unstable();
        tokens
    }

    /// 某个 token 的训练集 unigram 计数；未见返回 0。
    pub(crate) fn token_count(&self, token: u32) -> u64 {
        self.counts.get(&[token][..]).copied().unwrap_or(0)
    }

    /// 任意 gram（含上下文与目标）的训练集计数；未见返回 0。
    pub(crate) fn gram_count(&self, gram: &[u32]) -> u64 {
        self.counts.get(gram).copied().unwrap_or(0)
    }
}

/// 在留出章节上评估模型。
///
/// `nll_per_token` 是微平均（总 NLL 除以总 token 数），不是各章平均的再平均；
/// 这样长章节对结果的影响与它在语料中的 token 占比一致。
pub fn evaluate(model: &NgramModel, holdout: &[Vec<u32>], vocab_size: usize) -> NgramEval {
    let mut per_chapter_nll = Vec::with_capacity(holdout.len());
    let mut total_nll = 0.0;
    let mut n_tokens = 0u64;
    for chapter in holdout {
        let mut chapter_nll = 0.0;
        for (i, &token) in chapter.iter().enumerate() {
            let p = model.probability(chapter, i, token, vocab_size);
            chapter_nll += -p.ln();
        }
        per_chapter_nll.push(if chapter.is_empty() {
            0.0
        } else {
            chapter_nll / chapter.len() as f64
        });
        total_nll += chapter_nll;
        n_tokens += chapter.len() as u64;
    }
    NgramEval {
        nll_per_token: if n_tokens == 0 {
            0.0
        } else {
            total_nll / n_tokens as f64
        },
        n_tokens,
        per_chapter_nll,
    }
}

/// 训练集里出现过的固定阶 n-gram 集合。
///
/// 理想模型要在同一批留出位置上同时报 1..=4 阶覆盖，逐阶重建集合会重复
/// 扫描训练集；这里把集合与统计口径固定成可复用的对象。
pub struct CoverageTable {
    order: usize,
    seen: HashSet<Vec<u32>>,
}

impl CoverageTable {
    /// 在训练章节上收集 `order`-gram；`order` 为 0 时按 1 处理。
    pub fn build(train: &[Vec<u32>], order: usize) -> Self {
        let order = order.max(1);
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        for chapter in train {
            for window in chapter.windows(order) {
                seen.insert(window.to_vec());
            }
        }
        Self { order, seen }
    }

    /// 阶数。
    pub fn order(&self) -> usize {
        self.order
    }

    /// 某个留出 gram 是否在训练集出现。
    pub fn contains(&self, gram: &[u32]) -> bool {
        self.seen.contains(gram)
    }

    /// 留出集的按出现次数覆盖率；没有足够长的窗口时返回 1.0。
    pub fn coverage(&self, holdout: &[Vec<u32>]) -> f64 {
        let mut total = 0u64;
        let mut present = 0u64;
        for chapter in holdout {
            for window in chapter.windows(self.order) {
                total += 1;
                if self.seen.contains(window) {
                    present += 1;
                }
            }
        }
        if total == 0 {
            1.0
        } else {
            present as f64 / total as f64
        }
    }
}

/// 留出集中出现在训练集的 `order`-gram 比例。
///
/// `order=1` 时是 token 出现比例（按出现次数，不是去重后的 type 比例）。
/// 留出集没有足够的 token 组成任何 gram 时返回 1.0（空集视为完全覆盖）。
pub fn coverage(train: &[Vec<u32>], holdout: &[Vec<u32>], order: usize) -> f64 {
    CoverageTable::build(train, order).coverage(holdout)
}

/// 训练集内部的 n-gram 重复率：`1 - 不同 n-gram 数 / 总 n-gram 数`。
///
/// 与 [`coverage`] 一样按出现次数计，越接近 1 说明语料越模板化；
/// 没有 gram 时返回 0。
pub fn self_repeat(train: &[Vec<u32>], order: usize) -> f64 {
    let order = order.max(1);
    let mut distinct: HashSet<Vec<u32>> = HashSet::new();
    let mut total = 0u64;
    for chapter in train {
        for window in chapter.windows(order) {
            total += 1;
            distinct.insert(window.to_vec());
        }
    }
    if total == 0 {
        0.0
    } else {
        1.0 - distinct.len() as f64 / total as f64
    }
}

#[cfg(test)]
mod tests;
