//! 可接受集合 `C` 的零训练构造。
//!
//! `C` 不是「唯一正确 token」，而是训练集经验条件分布的后继头部：
//! 对每个留出位置，取最长可用上下文（1..=order 阶），保留
//! `p(y|ctx) ≥ tau × p_max` 的后继，最多 `cap` 个，并强制加入观测 token。
//!
//! 强制加入观测 token 的理由：`T*` 必须存在且落在模型词表里；数据里真实出现的
//! 续写按定义是可接受的。这样 `C` 非空，但**观测 token 是否被训练集上下文支持**
//! 仍单独报（`context_supported`），不会把「见过上下文」与「T* 存在」混为一谈。

use std::collections::HashMap;

use super::types::{AcceptableSet, TRAJ_MAX_ORDER};

/// 单个留出目标位置的支持信息。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PositionSupport {
    /// 留出段内的章号。
    pub chapter: usize,
    /// 章内位置（从 1 起；位置 0 没有左上下文，与 probe 口径一致被排除）。
    pub position: usize,
    /// 观测 token。
    pub token: u32,
    /// 观测 token 的训练集 unigram 计数。
    pub token_count: u64,
    /// 最长可用上下文阶数；没有训练集上下文时为 0。
    pub context_order: usize,
    /// 观测 token 是否被该上下文支持。
    pub context_supported: bool,
    /// 可接受集合大小。
    pub set_size: usize,
}

/// 构造可接受集合并返回逐位置支持信息。
pub(crate) fn build(
    train: &[Vec<u32>],
    holdout: &[Vec<u32>],
    order: usize,
    tau: f64,
    cap: usize,
) -> (AcceptableSet, Vec<PositionSupport>) {
    let order = order.clamp(1, TRAJ_MAX_ORDER);
    let cap = cap.max(1);
    let tau = tau.clamp(f64::MIN_POSITIVE, 1.0);

    let index = SuccessorIndex::new(train, order);

    let mut rows = Vec::new();
    for (chapter_idx, chapter) in holdout.iter().enumerate() {
        for position in 1..chapter.len() {
            let token = chapter[position];
            let token_count = index.unigram.get(&token).copied().unwrap_or(0);
            let (context_order, context_supported, set) =
                index.at(&chapter[..position], token, tau, cap);
            rows.push(PositionSupport {
                chapter: chapter_idx,
                position,
                token,
                token_count,
                context_order,
                context_supported,
                set_size: set.len(),
            });
        }
    }

    let n_positions = rows.len() as u64;
    let set_sizes: Vec<f64> = rows.iter().map(|row| row.set_size as f64).collect();
    let mean_set_size = if set_sizes.is_empty() {
        0.0
    } else {
        set_sizes.iter().sum::<f64>() / set_sizes.len() as f64
    };
    let max_set_size = rows.iter().map(|row| row.set_size).max().unwrap_or(0);
    let supported = rows.iter().filter(|row| row.context_supported).count() as f64;
    let oov = rows.iter().filter(|row| row.token_count == 0).count() as f64;
    let denom = n_positions.max(1) as f64;

    let summary = AcceptableSet {
        status: if rows.is_empty() {
            "coverage_gap".to_string()
        } else {
            "built".to_string()
        },
        construction: "empirical_ngram_successor_head".to_string(),
        order,
        threshold: tau,
        cap,
        include_observed: true,
        n_positions,
        mean_set_size,
        max_set_size,
        context_support_rate: supported / denom,
        oov_target_rate: oov / denom,
        note: "C = 训练集最长可用上下文的后继头部（p ≥ tau×p_max，cap 截断）∪ {观测 token}；\
               这是数据定义的可接受集合，不是人工语义可接受集"
            .to_string(),
    };
    (summary, rows)
}

/// Shared counts used both to build the frozen reference and recover its actual token events.
pub(crate) struct SuccessorIndex {
    order: usize,
    successors: HashMap<Vec<u32>, HashMap<u32, u64>>,
    unigram: HashMap<u32, u64>,
}

impl SuccessorIndex {
    pub(crate) fn new(train: &[Vec<u32>], order: usize) -> Self {
        let mut successors: HashMap<Vec<u32>, HashMap<u32, u64>> = HashMap::new();
        let mut unigram: HashMap<u32, u64> = HashMap::new();
        for chapter in train {
            for (i, &token) in chapter.iter().enumerate() {
                *unigram.entry(token).or_insert(0) += 1;
                let max_k = order.min(i);
                for k in 1..=max_k {
                    let ctx = &chapter[i - k..i];
                    *successors
                        .entry(ctx.to_vec())
                        .or_default()
                        .entry(token)
                        .or_insert(0) += 1;
                }
            }
        }
        Self {
            order,
            successors,
            unigram,
        }
    }

    pub(crate) fn at(
        &self,
        prefix: &[u32],
        observed: u32,
        tau: f64,
        cap: usize,
    ) -> (usize, bool, Vec<u32>) {
        let (order, counts) = (1..=self.order.min(prefix.len()))
            .rev()
            .find_map(|n| {
                self.successors
                    .get(&prefix[prefix.len() - n..])
                    .map(|table| (n, table))
            })
            .unwrap_or((0, &self.unigram));
        let mut tokens = head(
            counts.iter().map(|(&token, &count)| (token, count)),
            tau,
            cap,
        );
        if !tokens.contains(&observed) {
            tokens.push(observed);
        }
        (order, order > 0 && counts.contains_key(&observed), tokens)
    }
}

/// 按 `count ≥ tau × max_count` 选头部，按计数降序、id 升序截断到 `cap`。
fn head(counts: impl Iterator<Item = (u32, u64)>, tau: f64, cap: usize) -> Vec<u32> {
    let mut entries: Vec<(u32, u64)> = counts.collect();
    entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let Some(&(_, max_count)) = entries.first() else {
        return Vec::new();
    };
    let floor = tau * max_count as f64;
    let mut out = Vec::new();
    for (token, count) in entries {
        if count as f64 + 1e-12 < floor || out.len() >= cap {
            break;
        }
        out.push(token);
    }
    out
}
