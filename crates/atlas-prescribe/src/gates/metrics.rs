//! 闸门共用的数值工具：单位换算、区间与低秩梯度统计。
//!
//! 区间全部来自 bootstrap / 解析比例区间，没有任何手填数字；
//! 低秩统计的权重是模块梯度范数的平方，避免大层靠参数多而非梯度强取胜。

use std::collections::BTreeSet;

use crate::probe::{weighted_rank_energy, ProbeArtifact};

/// nats/token → bits/char。
pub(crate) fn bpc(nll_per_token: f64, tokens_per_char: f64) -> f64 {
    nll_per_token * tokens_per_char / std::f64::consts::LN_2
}

pub(crate) fn clamp_interval(mut interval: [f64; 2]) -> [f64; 2] {
    if interval[0] > interval[1] {
        interval.swap(0, 1);
    }
    [interval[0].max(0.0), interval[1].max(0.0)]
}

/// Wilson 比例区间（90% 双侧）。
pub(crate) fn wilson(p: f64, n: u64) -> [f64; 2] {
    if n == 0 {
        return [0.0, 1.0];
    }
    let n = n as f64;
    let z = 1.644_853_626_951_472_2;
    let denom = 1.0 + z * z / n;
    let center = p + z * z / (2.0 * n);
    let half = z * ((p * (1.0 - p) / n) + z * z / (4.0 * n * n)).sqrt();
    [
        ((center - half) / denom).clamp(0.0, 1.0),
        ((center + half) / denom).clamp(0.0, 1.0),
    ]
}

/// 低秩候选的逐模块统计。
pub(crate) struct LowRankStats {
    /// 加权前-r 奇异能量占比。
    pub rank_energy: f64,
    /// rank-r 线性化增益（bits/char）＝ headroom。
    pub total_gain_bpc: f64,
    /// rank-r 增益区间。
    pub total_interval_bpc: [f64; 2],
    /// 全梯度线性化增益（bits/char）；与上者之差＝ tax。
    pub full_gain_bpc: f64,
    /// 全梯度增益区间。
    pub full_interval_bpc: [f64; 2],
    /// 随机低秩子空间的增益（bits/char）。
    pub null_gain_bpc: f64,
    /// 随机子空间增益区间。
    pub null_interval_bpc: [f64; 2],
    /// 被覆盖的层数。
    pub covered_layers: usize,
    /// 目标模块数。
    pub target_modules: usize,
}

pub(crate) fn low_rank_stats(probe: &ProbeArtifact) -> LowRankStats {
    let targets: Vec<_> = probe.gradient.modules.iter().filter(|m| m.target).collect();
    let rank_energy = weighted_rank_energy(probe);
    let tpc = probe.corpus.tokens_per_char;
    let layers: BTreeSet<usize> = targets.iter().map(|m| m.layer).collect();
    LowRankStats {
        rank_energy,
        total_gain_bpc: bpc(probe.gradient.linearized_gain.value, tpc),
        total_interval_bpc: clamp_interval([
            bpc(probe.gradient.linearized_gain.interval[0], tpc),
            bpc(probe.gradient.linearized_gain.interval[1], tpc),
        ]),
        full_gain_bpc: bpc(probe.gradient.full_gain.value, tpc),
        full_interval_bpc: clamp_interval([
            bpc(probe.gradient.full_gain.interval[0], tpc),
            bpc(probe.gradient.full_gain.interval[1], tpc),
        ]),
        null_gain_bpc: bpc(probe.gradient.null_gain.value, tpc),
        null_interval_bpc: clamp_interval([
            bpc(probe.gradient.null_gain.interval[0], tpc),
            bpc(probe.gradient.null_gain.interval[1], tpc),
        ]),
        covered_layers: layers.len(),
        target_modules: targets.len(),
    }
}

#[cfg(test)]
mod tests;
