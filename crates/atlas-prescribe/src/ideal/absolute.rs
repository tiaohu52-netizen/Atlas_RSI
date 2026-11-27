//! n-gram 绝对上限的聚合。
//!
//! 逐位置打分由 [`super::score`] 完成；这里只负责把微平均 / 宏平均、逐章
//! NLL、bootstrap 区间和 top-k 命中率组装成 `absolute` 段。两层口径同时保留：
//! 微平均用于「每 token 上限」，宏平均用于与 probe 的按章再平均相减。

use crate::ideal::score::PositionScore;
use crate::ideal::types::AbsoluteCeiling;
use crate::stats::{bootstrap_mean_interval, mean};
use crate::BACKOFF_DISCOUNT;

const LN_2: f64 = std::f64::consts::LN_2;

/// 构造绝对上限。
pub(crate) fn build(
    scores: &[PositionScore],
    holdout_chapters: usize,
    tokens_per_char: Option<f64>,
    baseline_nll: Option<f64>,
    order: usize,
    resamples: usize,
    seed: u64,
) -> AbsoluteCeiling {
    let mut per_chapter_tokens = vec![0u64; holdout_chapters];
    let mut per_chapter_nll_sum = vec![0.0f64; holdout_chapters];
    let mut total_nll = 0.0f64;
    let mut top1 = 0u64;
    let mut top5 = 0u64;
    for score in scores {
        if let Some(slot) = per_chapter_nll_sum.get_mut(score.chapter) {
            *slot += score.nll;
            per_chapter_tokens[score.chapter] += 1;
        }
        total_nll += score.nll;
        top1 += u64::from(score.top1);
        top5 += u64::from(score.top5);
    }
    let per_chapter_nll: Vec<f64> = per_chapter_nll_sum
        .iter()
        .zip(&per_chapter_tokens)
        .map(|(sum, &n)| if n == 0 { 0.0 } else { sum / n as f64 })
        .collect();
    let n_tokens = scores.len() as u64;
    let nll_per_token = if n_tokens == 0 {
        0.0
    } else {
        total_nll / n_tokens as f64
    };
    let macro_nll_per_token = if per_chapter_nll.is_empty() {
        0.0
    } else {
        mean(&per_chapter_nll)
    };
    let bootstrap = if per_chapter_nll.is_empty() {
        [0.0, 0.0]
    } else {
        bootstrap_mean_interval(&per_chapter_nll, resamples, seed)
    };

    let bound_gap_nll = baseline_nll.map(|l0| l0 - macro_nll_per_token);
    let (status, is_upper_bound) = if n_tokens == 0 {
        ("coverage_gap".to_string(), None)
    } else {
        match bound_gap_nll {
            None => ("unchecked".to_string(), None),
            Some(gap) if gap >= -1e-9 => ("available".to_string(), Some(true)),
            Some(_) => ("not_upper_bound".to_string(), Some(false)),
        }
    };

    AbsoluteCeiling {
        status,
        is_upper_bound,
        construction: "empirical_ngram".to_string(),
        approx: "empirical_ngram".to_string(),
        order,
        smoothing: format!("stupid_backoff_d{BACKOFF_DISCOUNT}_add0.1"),
        nll_per_token,
        macro_nll_per_token,
        baseline_nll,
        bound_gap_nll,
        bpc: tokens_per_char.map(|tpc| nll_per_token * tpc / LN_2),
        bootstrap,
        n_tokens,
        per_chapter_tokens,
        per_chapter_nll,
        top1_hit: ratio(top1, n_tokens),
        top5_hit: ratio(top5, n_tokens),
        note: "n-gram 经验条件分布 + stupid backoff；top-k 与熵只在训练集见词表上归一化，未见 token 只算平滑兜底。nll 高于基座时标记 not_upper_bound，不当作上限使用"
            .to_string(),
    }
}

fn ratio(count: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        count as f64 / total as f64
    }
}
