//! 可达性与覆盖分层。
//!
//! 先于距离：n-gram 表只能改变训练集见过的 token，OOV 是真正不可达；
//! 不可达位置不进入距离平均，单独列出。所有分层共用同一批
//! [`PositionScore`]，避免不同分层各扫一遍语料、口径漂移。
//!
//! 熵分层用的是**见词表归一化**的近似熵（见 `score` 模块），因此分层名固定为
//! `entropy_quartile`，不冒称全词表 softmax 熵。

use std::collections::BTreeMap;

use crate::ideal::score::PositionScore;
use crate::ideal::types::{
    ReachabilityReport, Stratum, UnreachablePosition, IDEAL_MAX_ORDER, LISTED_UNREACHABLE_CAP,
};
use crate::ngram::CoverageTable;
use crate::stats::{mean, quantile};

/// 章内前 64 个位置单独报：这些位置的上下文最短，搬运类收益最高。
const RECENT64: usize = 64;

/// 构造可达性报告。`train` 只用于按阶统计留出 n-gram 覆盖率。
pub(crate) fn build(
    scores: &[PositionScore],
    train: &[Vec<u32>],
    holdout: &[Vec<u32>],
) -> ReachabilityReport {
    let n_positions = scores.len() as u64;
    let seen = scores.iter().filter(|s| s.seen).count() as u64;
    let unreachable_count = n_positions - seen;
    let target_seen_rate = ratio(seen, n_positions);

    let mut context_coverage = BTreeMap::new();
    for order in 1..=IDEAL_MAX_ORDER {
        let table = CoverageTable::build(train, order);
        context_coverage.insert(order.to_string(), table.coverage(holdout));
    }

    let low_context = scores
        .iter()
        .filter(|s| {
            s.seen && s.gram_eligible[1] && !s.gram_hit[1] // bigram 未见
        })
        .count() as u64;
    let bigram_eligible = scores
        .iter()
        .filter(|s| s.seen && s.gram_eligible[1])
        .count() as u64;

    let unreachable_positions: Vec<UnreachablePosition> = scores
        .iter()
        .filter(|s| !s.seen)
        .take(LISTED_UNREACHABLE_CAP)
        .map(|s| UnreachablePosition {
            chapter: s.chapter,
            position: s.position,
            token_id: s.token,
        })
        .collect();

    ReachabilityReport {
        n_positions,
        target_seen_rate,
        unreachable_count,
        unreachable_rate: ratio(unreachable_count, n_positions),
        context_coverage,
        low_context_rate: ratio(low_context, bigram_eligible),
        by_segment: segment_strata(scores),
        by_frequency: frequency_strata(scores),
        by_entropy_quartile: entropy_strata(scores),
        unreachable_positions,
        listed_unreachable_cap: LISTED_UNREACHABLE_CAP,
        note: "可达性按训练集 unigram 出现判定；OOV 对零训练 n-gram 表不可达，不计入距离平均"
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

fn stratum(name: &str, scores: &[&PositionScore]) -> Stratum {
    let n = scores.len() as u64;
    let seen = scores.iter().filter(|s| s.seen).count() as u64;
    let eligible4 = scores.iter().filter(|s| s.gram_eligible[3]).count() as u64;
    let hit4 = scores
        .iter()
        .filter(|s| s.gram_eligible[3] && s.gram_hit[3])
        .count() as u64;
    let nll: Vec<f64> = scores.iter().map(|s| s.nll).collect();
    let top1 = scores.iter().filter(|s| s.top1).count() as u64;
    Stratum {
        name: name.to_string(),
        n_positions: n,
        target_seen_rate: ratio(seen, n),
        coverage4: ratio(hit4, eligible4),
        nll_per_token: if nll.is_empty() { 0.0 } else { mean(&nll) },
        top1_hit: ratio(top1, n),
    }
}

fn segment_strata(scores: &[PositionScore]) -> Vec<Stratum> {
    let mut recent = Vec::new();
    let mut body = Vec::new();
    for score in scores {
        if score.position < RECENT64 {
            recent.push(score);
        } else {
            body.push(score);
        }
    }
    let mut out = Vec::new();
    if !recent.is_empty() {
        out.push(stratum("recent64", &recent));
    }
    if !body.is_empty() {
        out.push(stratum("body", &body));
    }
    out
}

fn frequency_strata(scores: &[PositionScore]) -> Vec<Stratum> {
    const NAMES: [&str; 5] = ["unseen", "freq_1", "freq_2_4", "freq_5_9", "freq_10_plus"];
    let mut out = Vec::new();
    for name in NAMES {
        let bucket: Vec<&PositionScore> = scores
            .iter()
            .filter(|s| frequency_bucket(s.token_count) == name)
            .collect();
        if !bucket.is_empty() {
            out.push(stratum(name, &bucket));
        }
    }
    out
}

fn frequency_bucket(count: u64) -> &'static str {
    match count {
        0 => "unseen",
        1 => "freq_1",
        2..=4 => "freq_2_4",
        5..=9 => "freq_5_9",
        _ => "freq_10_plus",
    }
}

fn entropy_strata(scores: &[PositionScore]) -> Vec<Stratum> {
    if scores.is_empty() {
        return Vec::new();
    }
    let values: Vec<f64> = scores.iter().map(|s| s.entropy_bits).collect();
    let q25 = quantile(&values, 0.25);
    let q50 = quantile(&values, 0.50);
    let q75 = quantile(&values, 0.75);
    let mut buckets: [Vec<&PositionScore>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for score in scores {
        let idx = if score.entropy_bits <= q25 {
            0
        } else if score.entropy_bits <= q50 {
            1
        } else if score.entropy_bits <= q75 {
            2
        } else {
            3
        };
        buckets[idx].push(score);
    }
    [
        "entropy_q1_low",
        "entropy_q2",
        "entropy_q3",
        "entropy_q4_high",
    ]
    .iter()
    .zip(&buckets)
    .filter(|(_, bucket)| !bucket.is_empty())
    .map(|(name, bucket)| stratum(name, bucket))
    .collect()
}
