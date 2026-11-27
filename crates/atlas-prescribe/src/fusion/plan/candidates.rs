use std::collections::{BTreeMap, BTreeSet};

use super::super::types::*;
use super::{Aggregated, InternalCandidate};

pub(crate) fn enumerate_candidates(
    small: &Aggregated,
    supply: &BTreeMap<i32, (BTreeMap<String, f64>, Option<f64>)>,
    cka: &FusionCka,
    thresholds: &FusionThresholds,
    lora_covered: f64,
) -> Vec<InternalCandidate> {
    let mut out = Vec::new();
    for (tap_raw, row) in &cka.cka {
        let Ok(tap) = tap_raw.parse::<i32>() else {
            continue;
        };
        if tap < thresholds.min_tap {
            continue;
        }
        let Some((supply_share, path_cos)) = supply.get(&tap) else {
            continue;
        };
        for (layer_raw, cka_value) in row {
            let Ok(site) = layer_raw.parse::<i32>() else {
                continue;
            };
            if site < 0 || tap < site {
                continue;
            }
            let mut status = CandidateStatus::Eligible;
            let mut why: Vec<String> = Vec::new();
            if *cka_value < thresholds.probe_floor {
                status = CandidateStatus::Excluded;
                why.push(format!(
                    "CKA {cka_value:.3} 低于 probe_floor {:.2}",
                    thresholds.probe_floor
                ));
            } else if *cka_value < thresholds.cka_floor {
                status = CandidateStatus::NeedsProbe;
                why.push(format!(
                    "CKA {cka_value:.3} 低于 cka_floor {:.2}",
                    thresholds.cka_floor
                ));
            }
            match path_cos {
                None => {
                    if status != CandidateStatus::Excluded {
                        status = CandidateStatus::NeedsProbe;
                    }
                    why.push("big 累计路径 cos 未测".to_string());
                }
                Some(cos) if *cos < thresholds.path_veto_floor => {
                    status = CandidateStatus::Excluded;
                    why.push(format!(
                        "big 累计路径 cos {cos:+.3} 低于 veto {:.2}",
                        thresholds.path_veto_floor
                    ));
                }
                Some(cos) if *cos < thresholds.path_floor => {
                    if status != CandidateStatus::Excluded {
                        status = CandidateStatus::NeedsProbe;
                    }
                    why.push(format!(
                        "big 累计路径 cos {cos:+.3} 低于 path_floor {:.2}：直通方向反理想",
                        thresholds.path_floor
                    ));
                }
                Some(_) => {}
            }

            let mut covered_cells = BTreeSet::new();
            let mut weights = BTreeMap::new();
            let mut role_energy: BTreeMap<String, f64> = BTreeMap::new();
            let mut downstream = 0.0;
            let mut matched = 0.0;
            let mut weighted = 0.0;
            for ((layer, role), cell) in &small.cells {
                if *layer < site || cell.deficit() <= 0.0 {
                    continue;
                }
                let share = supply_share.get(role).copied().unwrap_or(0.0);
                let weight = share * cka_value;
                downstream += cell.deficit();
                weighted += cell.deficit() * weight;
                *role_energy.entry(role.clone()).or_insert(0.0) += cell.deficit();
                if *layer == site {
                    matched += cell.deficit() * weight;
                }
                covered_cells.insert((*layer, role.clone()));
                weights.insert((*layer, role.clone()), weight);
            }
            if downstream <= 0.0 {
                status = CandidateStatus::Excluded;
                why.push("下游没有欠能".to_string());
            }
            let union = (lora_covered + downstream) / small.total;
            let weighted_reach = (lora_covered + weighted) / small.total;
            let role_share: BTreeMap<String, f64> = role_energy
                .iter()
                .map(|(role, energy)| (role.clone(), energy / small.total))
                .collect();
            let state_role = role_share.keys().any(|r| r == "ssm" || r == "embed");
            let path_anti = path_cos.map(|c| c < thresholds.path_floor).unwrap_or(true);
            let interface = if state_role && (path_anti || *cka_value < thresholds.cka_floor) {
                InterfaceClass::RoleConditionedCrossAttention
            } else if state_role {
                InterfaceClass::CausalCrossAttention
            } else if path_anti {
                InterfaceClass::RoleConditionedCrossAttention
            } else {
                InterfaceClass::GatedResidual
            };
            out.push(InternalCandidate {
                candidate: BridgeCandidate {
                    small_layer: site,
                    big_tap: tap,
                    cka: *cka_value,
                    matched_deficit_share: matched / small.total,
                    downstream_deficit_share: downstream / small.total,
                    marginal_reach_frac: downstream / small.total,
                    union_reach_frac: union,
                    weighted_reach_frac: weighted_reach,
                    role_share,
                    supply_share: supply_share.clone(),
                    supply_path_cos: *path_cos,
                    interface,
                    status,
                    reasons: why,
                },
                cells: covered_cells,
                weights,
            });
        }
    }
    out.sort_by(|a, b| {
        status_rank(a.candidate.status)
            .cmp(&status_rank(b.candidate.status))
            .then_with(|| {
                if a.candidate.status == CandidateStatus::Eligible {
                    b.candidate
                        .weighted_reach_frac
                        .total_cmp(&a.candidate.weighted_reach_frac)
                } else {
                    b.candidate.cka.total_cmp(&a.candidate.cka)
                }
            })
            .then_with(|| {
                b.candidate
                    .union_reach_frac
                    .total_cmp(&a.candidate.union_reach_frac)
            })
            .then_with(|| a.candidate.small_layer.cmp(&b.candidate.small_layer))
            .then_with(|| a.candidate.big_tap.cmp(&b.candidate.big_tap))
    });
    out
}

fn status_rank(status: CandidateStatus) -> u8 {
    match status {
        CandidateStatus::Eligible => 0,
        CandidateStatus::NeedsProbe => 1,
        CandidateStatus::Excluded => 2,
    }
}
