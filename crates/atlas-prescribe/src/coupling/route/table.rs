//! 解表索引与行投影：把逐格点解变成按层可查的候选表。
//!
//! 这是 `route` 的纯数据准备层：只读解表、按状态与幅度门索引、把被拒/选中
//! 格点投影成输出行，不做组合选择。

use std::collections::{BTreeMap, BTreeSet};

use super::{Exchange, Lookup, RejectedSite, RouteLayer};
use crate::coupling::types::{CouplingSolution, SiteSolution, SiteStatus};

pub(super) fn index<'a>(
    solution: &'a CouplingSolution,
    ceiling: Option<f64>,
    only: Option<&BTreeSet<(usize, usize)>>,
) -> Lookup<'a> {
    let mut eligible: BTreeMap<(usize, usize), &'a SiteSolution> = BTreeMap::new();
    let mut all_solved: BTreeMap<(usize, usize), &'a SiteSolution> = BTreeMap::new();
    let mut unsolved_best: BTreeMap<usize, &'a SiteSolution> = BTreeMap::new();
    let mut excluded = 0usize;
    for site in &solution.sites {
        match site.status {
            SiteStatus::Solved => {
                let key = (site.small_layer, site.big_tap);
                all_solved
                    .entry(key)
                    .and_modify(|old| {
                        if site.effective_gain_at_budget > old.effective_gain_at_budget {
                            *old = site;
                        }
                    })
                    .or_insert(site);
                let selected = only.map(|keys| keys.contains(&key)).unwrap_or(true);
                if selected
                    && ceiling
                        .map(|limit| site.displacement_ratio <= limit)
                        .unwrap_or(true)
                {
                    eligible
                        .entry(key)
                        .and_modify(|old| {
                            if site.effective_gain_at_budget > old.effective_gain_at_budget {
                                *old = site;
                            }
                        })
                        .or_insert(site);
                } else {
                    excluded += 1;
                }
            }
            _ => {
                unsolved_best
                    .entry(site.small_layer)
                    .and_modify(|old| {
                        if site.effective_gain > old.effective_gain {
                            *old = site;
                        }
                    })
                    .or_insert(site);
            }
        }
    }
    Lookup {
        eligible,
        all_solved,
        unsolved_best,
        excluded,
    }
}

/// 每层被拒格点：优先给“最接近可执行”的（幅度最小），没有 solved 时给增益最大的未解格点。
pub(super) fn rejections<'a>(table: &Lookup<'a>) -> BTreeMap<usize, &'a SiteSolution> {
    let mut out: BTreeMap<usize, &'a SiteSolution> = BTreeMap::new();
    for ((layer, _tap), site) in &table.all_solved {
        if table.eligible.keys().any(|(l, _)| l == layer) {
            continue;
        }
        out.entry(*layer)
            .and_modify(|old| {
                if site.displacement_ratio < old.displacement_ratio {
                    *old = site;
                }
            })
            .or_insert(site);
    }
    for (layer, site) in &table.unsolved_best {
        out.entry(*layer).or_insert(site);
    }
    out
}

pub(super) fn to_rejected(site: &SiteSolution) -> RejectedSite {
    RejectedSite {
        big_tap: site.big_tap,
        status: site.status,
        gain: site.gain,
        effective_gain: site.effective_gain,
        null_z: site.null_z,
        path_binding: site.path.as_ref().map(|p| p.binding).unwrap_or(false),
        displacement_ratio: site.displacement_ratio,
    }
}

pub(super) fn selected_row(layer: usize, site: &SiteSolution) -> RouteLayer {
    RouteLayer {
        small_layer: layer,
        big_tap: Some(site.big_tap),
        gain: site.effective_gain_at_budget,
        capture: site.capture,
        null_z: site.null_z,
        residual_share: (1.0 - site.capture).clamp(0.0, 1.0),
        weight_update: false,
        best_rejected: None,
    }
}

pub(super) fn rejected_row(layer: usize, rejected: Option<&&SiteSolution>) -> RouteLayer {
    RouteLayer {
        small_layer: layer,
        big_tap: None,
        gain: 0.0,
        capture: 0.0,
        null_z: 0.0,
        residual_share: 1.0,
        weight_update: true,
        best_rejected: rejected.map(|site| to_rejected(site)),
    }
}

pub(super) fn exchange_of(site: &SiteSolution) -> Exchange {
    Exchange {
        small_layer: site.small_layer,
        big_tap: site.big_tap,
        gain: site.effective_gain_at_budget,
        capture: site.capture,
        required_rank: site.required_rank,
        displacement_ratio: site.displacement_ratio,
        amplitude_risk: site.displacement_ratio > 1.0,
        path_margin_after: site.path.as_ref().map(|p| p.margin_after),
    }
}
