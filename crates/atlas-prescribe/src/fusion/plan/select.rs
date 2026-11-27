use std::collections::{BTreeMap, BTreeSet};

use super::super::types::*;
use super::{Aggregated, InternalCandidate, SelectedInternal};

pub(crate) fn select_bridges(
    candidates: &[InternalCandidate],
    small: &Aggregated,
    lora_covered: f64,
    budget: usize,
) -> Vec<SelectedInternal> {
    let mut covered: BTreeSet<(i32, String)> = BTreeSet::new();
    let mut best_weight: BTreeMap<(i32, String), f64> = BTreeMap::new();
    let mut selected = Vec::new();
    for _ in 0..budget {
        let mut best: Option<&InternalCandidate> = None;
        let mut best_gain = 0.0;
        for candidate in candidates {
            if candidate.candidate.status != CandidateStatus::Eligible {
                continue;
            }
            let gain: f64 = candidate
                .cells
                .difference(&covered)
                .filter_map(|key| small.cells.get(key).map(|c| c.deficit()))
                .sum();
            if gain > best_gain + 1e-12
                || ((gain - best_gain).abs() <= 1e-12
                    && best.is_none()
                    && !candidate.cells.is_subset(&covered))
            {
                best = Some(candidate);
                best_gain = gain;
            }
        }
        let Some(chosen) = best else {
            break;
        };
        let mut newly = 0.0;
        let mut role_energy: BTreeMap<String, f64> = BTreeMap::new();
        let mut cells = BTreeSet::new();
        for key in &chosen.cells {
            let cell = &small.cells[key];
            if covered.contains(key) {
                continue;
            }
            cells.insert(key.clone());
            newly += cell.deficit();
            *role_energy.entry(key.1.clone()).or_insert(0.0) += cell.deficit();
            covered.insert(key.clone());
            let weight = chosen.weights[key];
            best_weight
                .entry(key.clone())
                .and_modify(|w| *w = w.max(weight))
                .or_insert(weight);
        }
        if newly <= 0.0 {
            break;
        }
        let union = (lora_covered
            + covered
                .iter()
                .map(|k| small.cells[k].deficit())
                .sum::<f64>())
            / small.total;
        let weighted = (lora_covered
            + covered
                .iter()
                .map(|k| small.cells[k].deficit() * best_weight[k])
                .sum::<f64>())
            / small.total;
        selected.push(SelectedInternal {
            cells: cells.clone(),
            bridge: SelectedBridge {
                small_layer: chosen.candidate.small_layer,
                big_tap: chosen.candidate.big_tap,
                cka: chosen.candidate.cka,
                newly_covered_share: newly / small.total,
                union_reach_frac: union,
                weighted_reach_frac: weighted,
                role_share: role_energy
                    .iter()
                    .map(|(role, energy)| (role.clone(), energy / small.total))
                    .collect(),
                interface: chosen.candidate.interface,
                supply_path_cos: chosen.candidate.supply_path_cos,
            },
        });
    }
    selected
}

pub(crate) fn possibility(
    small: &Aggregated,
    candidates: &[InternalCandidate],
    lora_covered: f64,
    deficit_total: f64,
    thresholds: &FusionThresholds,
) -> Possibility {
    let mut deficit_by_role: BTreeMap<String, f64> = BTreeMap::new();
    for ((_, role), cell) in &small.cells {
        *deficit_by_role.entry(role.clone()).or_insert(0.0) += cell.deficit();
    }
    for value in deficit_by_role.values_mut() {
        *value /= small.total;
    }
    let site_of = |c: &InternalCandidate| SiteRef {
        small_layer: c.candidate.small_layer,
        big_tap: c.candidate.big_tap,
        cka: c.candidate.cka,
        status: c.candidate.status,
        marginal_reach_frac: c.candidate.marginal_reach_frac,
    };
    let best_by = |pred: &dyn Fn(CandidateStatus) -> bool| -> Option<&InternalCandidate> {
        candidates
            .iter()
            .filter(|c| pred(c.candidate.status))
            .max_by(|a, b| {
                a.candidate
                    .union_reach_frac
                    .total_cmp(&b.candidate.union_reach_frac)
                    .then_with(|| {
                        a.candidate
                            .weighted_reach_frac
                            .total_cmp(&b.candidate.weighted_reach_frac)
                    })
                    .then_with(|| a.candidate.cka.total_cmp(&b.candidate.cka))
            })
    };
    let best_geometry = candidates
        .iter()
        .filter(|c| {
            c.candidate.cka >= thresholds.cka_floor
                && c.candidate.status != CandidateStatus::Excluded
        })
        .max_by(|a, b| {
            a.candidate
                .union_reach_frac
                .total_cmp(&b.candidate.union_reach_frac)
                .then_with(|| {
                    a.candidate
                        .weighted_reach_frac
                        .total_cmp(&b.candidate.weighted_reach_frac)
                })
                .then_with(|| a.candidate.cka.total_cmp(&b.candidate.cka))
        });
    let gate_pass = best_by(&|s| s == CandidateStatus::Eligible);
    let conditional = candidates
        .iter()
        .filter(|c| {
            c.candidate.status == CandidateStatus::NeedsProbe
                && c.candidate.cka >= thresholds.cka_floor
        })
        .max_by(|a, b| {
            a.candidate
                .union_reach_frac
                .total_cmp(&b.candidate.union_reach_frac)
                .then_with(|| {
                    a.candidate
                        .weighted_reach_frac
                        .total_cmp(&b.candidate.weighted_reach_frac)
                })
                .then_with(|| a.candidate.cka.total_cmp(&b.candidate.cka))
        });
    Possibility {
        lora_reach_frac: lora_covered / small.total,
        deficit_frac: deficit_total / small.total,
        deficit_by_role,
        max_structural_reach_frac: best_geometry.map(|c| c.candidate.union_reach_frac),
        max_structural_site: best_geometry.map(site_of),
        gate_pass_reach_frac: gate_pass.map(|c| c.candidate.union_reach_frac),
        gate_pass_site: gate_pass.map(site_of),
        conditional_reach_frac: conditional.map(|c| c.candidate.union_reach_frac),
        conditional_site: conditional.map(site_of),
    }
}

pub(crate) fn sensitivity(
    candidates: &[InternalCandidate],
    thresholds: &FusionThresholds,
) -> Vec<SensitivityRow> {
    thresholds
        .sensitivity_floors
        .iter()
        .map(|floor| {
            let feasible: Vec<&InternalCandidate> = candidates
                .iter()
                .filter(|c| {
                    c.candidate.cka >= *floor
                        && c.candidate.small_layer >= 0
                        && c.candidate.big_tap >= thresholds.min_tap
                        && c.candidate.big_tap >= c.candidate.small_layer
                        && c.candidate.downstream_deficit_share > 0.0
                })
                .collect();
            let best = feasible.iter().copied().max_by(|a, b| {
                a.candidate
                    .union_reach_frac
                    .total_cmp(&b.candidate.union_reach_frac)
                    .then_with(|| {
                        a.candidate
                            .weighted_reach_frac
                            .total_cmp(&b.candidate.weighted_reach_frac)
                    })
                    .then_with(|| a.candidate.cka.total_cmp(&b.candidate.cka))
            });
            SensitivityRow {
                cka_floor: *floor,
                n_candidates: feasible.len(),
                best_site: best.map(|c| SiteRef {
                    small_layer: c.candidate.small_layer,
                    big_tap: c.candidate.big_tap,
                    cka: c.candidate.cka,
                    status: c.candidate.status,
                    marginal_reach_frac: c.candidate.marginal_reach_frac,
                }),
                union_reach_frac: best.map(|c| c.candidate.union_reach_frac),
            }
        })
        .collect()
}
