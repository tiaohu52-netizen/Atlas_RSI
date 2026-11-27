//! 轨迹分层读数：按熵、频次、章内位置切分，并报告决策区域漂移。
//!
//! 分层只做**描述**，不参与 `ρ/κ/分叉` 判定。所有读数都是位置平均，
//! 与 `D_traj,r` 的「章均值再平均」不同；`aggregation` 字段明确写出口径，
//! 不把两者混在一起比较。

use crate::audit::trace::{TraceStep, TrajectoryTrace};
use crate::audit::types::{AuditRegionShift, LayerBin, LayerSeries, LayerStep};
use crate::ideal_traj::acceptable::PositionSupport;
use crate::stats::{mean, quantile};

const ENTROPY_BINS: [&str; 4] = [
    "entropy_q1_low",
    "entropy_q2",
    "entropy_q3",
    "entropy_q4_high",
];
const FREQUENCY_BINS: [&str; 5] = ["unseen", "freq_1", "freq_2_4", "freq_5_9", "freq_10_plus"];
const POSITION_BINS: [&str; 4] = ["entry", "first16", "recent64", "body"];

/// 构建分层序列与区域漂移。
pub(crate) fn build(
    rows: &[PositionSupport],
    trace: &TrajectoryTrace,
) -> (Vec<LayerSeries>, AuditRegionShift) {
    let n = rows.len();
    let fixed_entropy = entropy_series(trace, true);
    let current_entropy = entropy_series(trace, false);
    let frequency = frequency_series(rows, trace);
    let position = position_series(rows, trace);
    let region_shift = region_shift(trace, n);
    (
        vec![fixed_entropy, current_entropy, frequency, position],
        region_shift,
    )
}

fn entropy_series(trace: &TrajectoryTrace, fixed: bool) -> LayerSeries {
    let base = &trace.steps[0];
    let base_cut = entropy_cuts(&base.entropy_bits);
    let membership = if fixed {
        "fixed_t0"
    } else {
        "current_per_step"
    };
    let mut steps = Vec::with_capacity(trace.steps.len());
    for step in &trace.steps {
        let cuts = if fixed {
            base_cut
        } else {
            entropy_cuts(&step.entropy_bits)
        };
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 4];
        for (idx, value) in step.entropy_bits.iter().enumerate() {
            buckets[entropy_bucket(*value, &cuts)].push(idx);
        }
        steps.push(layer_step(step, &buckets, &ENTROPY_BINS));
    }
    LayerSeries {
        stratum: "entropy_quartile".to_string(),
        membership: membership.to_string(),
        bins: ENTROPY_BINS.iter().map(|name| name.to_string()).collect(),
        aggregation: "position_mean".to_string(),
        steps,
    }
}

fn frequency_series(rows: &[PositionSupport], trace: &TrajectoryTrace) -> LayerSeries {
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 5];
    for (idx, row) in rows.iter().enumerate() {
        let bucket = match row.token_count {
            0 => 0,
            1 => 1,
            2..=4 => 2,
            5..=9 => 3,
            _ => 4,
        };
        buckets[bucket].push(idx);
    }
    let steps = trace
        .steps
        .iter()
        .map(|step| layer_step(step, &buckets, &FREQUENCY_BINS))
        .collect();
    LayerSeries {
        stratum: "frequency".to_string(),
        membership: "static".to_string(),
        bins: FREQUENCY_BINS.iter().map(|name| name.to_string()).collect(),
        aggregation: "position_mean".to_string(),
        steps,
    }
}

fn position_series(rows: &[PositionSupport], trace: &TrajectoryTrace) -> LayerSeries {
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 4];
    for (idx, row) in rows.iter().enumerate() {
        if row.position == 1 {
            buckets[0].push(idx);
        }
        if row.position <= 16 {
            buckets[1].push(idx);
        }
        if row.position < 64 {
            buckets[2].push(idx);
        } else {
            buckets[3].push(idx);
        }
    }
    let steps = trace
        .steps
        .iter()
        .map(|step| layer_step(step, &buckets, &POSITION_BINS))
        .collect();
    LayerSeries {
        stratum: "position".to_string(),
        membership: "static".to_string(),
        bins: POSITION_BINS.iter().map(|name| name.to_string()).collect(),
        aggregation:
            "position_mean; bins 可重叠（entry ⊂ first16，first16 与 recent64 也可能重叠）"
                .to_string(),
        steps,
    }
}

fn layer_step(step: &TraceStep, buckets: &[Vec<usize>], names: &[&str]) -> LayerStep {
    let bins = buckets
        .iter()
        .zip(names)
        .map(|(indices, name)| {
            if indices.is_empty() {
                return LayerBin {
                    bin: (*name).to_string(),
                    n_positions: 0,
                    nll: None,
                    top1_hit: None,
                };
            }
            let nll = mean(
                &indices
                    .iter()
                    .map(|idx| step.nll_per_position[*idx])
                    .collect::<Vec<_>>(),
            );
            let hit = mean(
                &indices
                    .iter()
                    .map(|idx| (step.hit_bits.as_bytes()[*idx] == b'1') as u8 as f64)
                    .collect::<Vec<_>>(),
            );
            LayerBin {
                bin: (*name).to_string(),
                n_positions: indices.len() as u64,
                nll: Some(nll),
                top1_hit: Some(hit),
            }
        })
        .collect();
    LayerStep {
        step: step.step,
        bins,
    }
}

fn entropy_cuts(values: &[f64]) -> [f64; 3] {
    [
        quantile(values, 0.25),
        quantile(values, 0.50),
        quantile(values, 0.75),
    ]
}

fn entropy_bucket(value: f64, cuts: &[f64; 3]) -> usize {
    if value <= cuts[0] {
        0
    } else if value <= cuts[1] {
        1
    } else if value <= cuts[2] {
        2
    } else {
        3
    }
}

fn region_shift(trace: &TrajectoryTrace, n: usize) -> AuditRegionShift {
    let first = trace.steps.first().expect("trace 校验保证至少有一个 step");
    let last = trace.steps.last().expect("trace 校验保证至少有一个 step");
    let first_cut = quantile(&first.entropy_bits, 0.75);
    let last_cut = quantile(&last.entropy_bits, 0.75);
    let fixed: std::collections::BTreeSet<usize> = (0..n)
        .filter(|idx| first.entropy_bits[*idx] > first_cut)
        .collect();
    let current: std::collections::BTreeSet<usize> = (0..n)
        .filter(|idx| last.entropy_bits[*idx] > last_cut)
        .collect();
    let overlap = fixed.intersection(&current).count();
    let union = fixed.union(&current).count();
    AuditRegionShift {
        fixed_high_entropy_positions: fixed.len() as u64,
        final_high_entropy_positions: current.len() as u64,
        overlap: overlap as u64,
        jaccard: if union == 0 {
            None
        } else {
            Some(overlap as f64 / union as f64)
        },
        note: "高熵区域 = 当前熵测量 > 上四分位；固定区域用 t=0，当前区域用最后 step；\
jaccard 低表示训练把决策集中到了不同位置"
            .to_string(),
    }
}
