//! 留出位置的逐 token 打分。
//!
//! 这是理想模型的测量核心：同一遍扫描同时得到目标 NLL、见词表排名、
//! 预测熵和 1..=4 阶上下文命中。**top-k 与熵只在训练集见过的 token 上归一化**，
//! 因为未见 token 只有平滑兜底，不属于零训练构造的知识；该口径写进 artifact 的
//! `note`，不做「全词表精确 softmax」的假声明。

use crate::ideal::types::IDEAL_MAX_ORDER;
use crate::ngram::NgramModel;

const LN_2: f64 = std::f64::consts::LN_2;

/// 单个别位置的读数。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PositionScore {
    /// 留出段内的章号。
    pub chapter: usize,
    /// 章内位置。
    pub position: usize,
    /// 目标 token。
    pub token: u32,
    /// 目标 NLL（nats）。
    pub nll: f64,
    /// 训练集 unigram 计数。
    pub token_count: u64,
    /// 目标 token 是否在训练集出现过。
    pub seen: bool,
    /// 在见词表上的排名（1 起）；未见为 None。
    pub rank: Option<usize>,
    /// 是否 top-1。
    pub top1: bool,
    /// 是否 top-5。
    pub top5: bool,
    /// 见词表归一化的预测熵（bit）。
    pub entropy_bits: f64,
    /// 1..=4 阶上下文（含目标）是否在训练集出现。
    pub gram_hit: [bool; IDEAL_MAX_ORDER],
    /// 该阶是否有足够的左上下文可判定。
    pub gram_eligible: [bool; IDEAL_MAX_ORDER],
}

/// 对全部留出位置打分。
pub(crate) fn score_holdout(
    model: &NgramModel,
    holdout: &[Vec<u32>],
    vocab_size: usize,
) -> Vec<PositionScore> {
    let observed = model.observed_tokens();
    let mut out = Vec::new();
    for (chapter_idx, chapter) in holdout.iter().enumerate() {
        for (position, &token) in chapter.iter().enumerate() {
            let p_target = model.probability(chapter, position, token, vocab_size);
            let nll = -p_target.ln();
            let count = model.token_count(token);
            let seen = count > 0;

            let mut greater = 0usize;
            let mut probability_sum = 0.0f64;
            let mut entropy_sum = 0.0f64;
            for &candidate in &observed {
                let p = model.probability(chapter, position, candidate, vocab_size);
                probability_sum += p;
                if p > 0.0 {
                    entropy_sum -= p * p.ln();
                }
                // 并列时 id 小的在前，与 top-k 排序口径一致。
                if p > p_target || (p == p_target && candidate < token) {
                    greater += 1;
                }
            }
            let rank = seen.then_some(greater + 1);
            let entropy_bits = if probability_sum > 0.0 {
                // 先按见词表质量归一化，再换算成 bit；等价于
                // -Σ(p/s)ln(p/s) / ln2 = (entropy_sum/s + ln s) / ln2。
                ((entropy_sum / probability_sum) + probability_sum.ln()) / LN_2
            } else {
                0.0
            };

            let mut gram_hit = [false; IDEAL_MAX_ORDER];
            let mut gram_eligible = [false; IDEAL_MAX_ORDER];
            for order in 1..=IDEAL_MAX_ORDER {
                if position + 1 < order {
                    continue;
                }
                gram_eligible[order - 1] = true;
                let start = position + 1 - order;
                gram_hit[order - 1] = model.gram_count(&chapter[start..=position]) > 0;
            }

            out.push(PositionScore {
                chapter: chapter_idx,
                position,
                token,
                nll,
                token_count: count,
                seen,
                rank,
                top1: rank == Some(1),
                top5: rank.is_some_and(|r| r <= 5),
                entropy_bits,
                gram_hit,
                gram_eligible,
            });
        }
    }
    out
}
