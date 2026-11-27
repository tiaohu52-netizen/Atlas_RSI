use std::cmp::Ordering;

use super::super::types::{Fitness, FitnessStatus, ParetoStatus};

/// 只给四门全过的臂排名；测度内按 `overall.delta_ce` 降序。
pub fn rank(fitness: &mut [Fitness]) {
    let mut ranked: Vec<(usize, f64)> = fitness
        .iter()
        .enumerate()
        .filter(|(_, item)| item.verdict == FitnessStatus::Train)
        .map(|(index, item)| (index, item.overall.delta_ce))
        .collect();
    ranked.sort_by(|left, right| right.1.partial_cmp(&left.1).unwrap_or(Ordering::Equal));
    for item in fitness.iter_mut() {
        item.rank = None;
    }
    for (position, (index, _)) in ranked.into_iter().enumerate() {
        fitness[index].rank = Some(position + 1);
    }
}

/// 多测度 Pareto 前沿：CE 增益与 top-1 命中增益都不低于对方，且至少一项严格更高。
///
/// 只比较 `train` 臂；任一训练臂缺命中率测量时**整体返回 unavailable**
/// （写 `hit_delta` 缺测），不拿部分点伪造前沿。`rank` 仍保持单测度排序，
/// 两者不互相替代。
pub fn pareto(fitness: &mut [Fitness]) {
    for item in fitness.iter_mut() {
        item.pareto = None;
    }
    let incomplete = fitness
        .iter()
        .any(|item| item.verdict == FitnessStatus::Train && item.overall.hit_delta.is_none());
    if incomplete {
        for item in fitness.iter_mut() {
            if item.verdict == FitnessStatus::Train
                && !item
                    .missing_measurements
                    .iter()
                    .any(|name| name == "hit_delta")
            {
                item.missing_measurements.push("hit_delta".to_string());
            }
        }
        return;
    }
    let points: Vec<(usize, f64, f64)> = fitness
        .iter()
        .enumerate()
        .filter(|(_, item)| item.verdict == FitnessStatus::Train)
        .filter_map(|(index, item)| {
            item.overall
                .hit_delta
                .map(|hit| (index, item.overall.delta_ce, hit))
        })
        .collect();
    for &(index, ce, hit) in &points {
        let dominated = points.iter().any(|&(other, other_ce, other_hit)| {
            other != index
                && other_ce >= ce
                && other_hit >= hit
                && (other_ce > ce || other_hit > hit)
        });
        fitness[index].pareto = Some(ParetoStatus {
            on_front: !dominated,
            axes: vec!["delta_ce(max)".to_string(), "delta_hit(max)".to_string()],
            basis: "declared_measures_on_train_arms".to_string(),
        });
    }
}
