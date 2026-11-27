//! 融合规划求解：从两份投影场 + CKA 推导接桥位置、覆盖与接口类型。
//!
//! 关键口径（避免把“结构可达”说成“训练有效”）：
//! - `deficit` 只表示 **LoRA 结构掩码够不到** 的目标能量；
//! - 桥在层 `s` 的结构覆盖 = 层 >= s 且角色不可被 LoRA 覆盖的欠能；
//! - `weighted_reach` 再用 big tap 的累计角色供给份额与 CKA 折算；
//! - 路径方向单独过门，不能用覆盖高分补救；
//! - 收益、可辨识性与 null band 不在本模块内决定。

mod aggregate;
mod candidates;
mod report;
mod select;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::verdict::FieldArtifact;

use super::types::*;

use aggregate::{aggregate, big_n_layers, covered_energy, supply_by_tap};
use candidates::enumerate_candidates;
use report::{missing, model_summary, reasons};
use select::{possibility, select_bridges, sensitivity};

#[derive(Debug, Clone, Default)]
pub(crate) struct CellAcc {
    target: f64,
    response: f64,
    reach_num: f64,
    cos_num: f64,
    cos_weight: f64,
}

impl CellAcc {
    fn reach(&self) -> f64 {
        if self.target > 0.0 {
            (self.reach_num / self.target).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn deficit(&self) -> f64 {
        self.target * (1.0 - self.reach())
    }

    fn path_cos(&self) -> Option<f64> {
        if self.cos_weight > 0.0 {
            Some(self.cos_num / self.cos_weight)
        } else {
            None
        }
    }
}

/// 一份场的聚合结果。
pub(crate) struct Aggregated {
    cells: BTreeMap<(i32, String), CellAcc>,
    total: f64,
    response_total: f64,
}

/// 内部候选：契约字段 + 覆盖格子集合。
pub(crate) struct InternalCandidate {
    candidate: BridgeCandidate,
    cells: BTreeSet<(i32, String)>,
    weights: BTreeMap<(i32, String), f64>,
}

pub(crate) struct SelectedInternal {
    cells: BTreeSet<(i32, String)>,
    bridge: SelectedBridge,
}

/// 规划主入口。
pub fn plan_fusion(
    small: &FieldArtifact,
    big: &FieldArtifact,
    cka: &FusionCka,
    thresholds: FusionThresholds,
    created_at: &str,
) -> Result<FusionPlan, String> {
    small.validate()?;
    big.validate()?;
    cka.validate()?;
    thresholds.validate()?;

    let small_agg = aggregate(small)?;
    let big_agg = aggregate(big)?;
    if (small_agg.total - small.summary.target_energy_total).abs()
        > 1e-6 * small.summary.target_energy_total.max(1.0)
    {
        return Err(format!(
            "small 角色能量 {:.6} 与 summary {:.6} 不一致",
            small_agg.total, small.summary.target_energy_total
        ));
    }
    if (big_agg.total - big.summary.target_energy_total).abs()
        > 1e-6 * big.summary.target_energy_total.max(1.0)
    {
        return Err(format!(
            "big 角色能量 {:.6} 与 summary {:.6} 不一致",
            big_agg.total, big.summary.target_energy_total
        ));
    }

    let lora_covered = covered_energy(&small_agg);
    let big_covered = covered_energy(&big_agg);
    let deficit_total = small_agg.total - lora_covered;
    let supply = supply_by_tap(&big_agg, big_n_layers(big));
    let candidates = enumerate_candidates(&small_agg, &supply, cka, &thresholds, lora_covered);

    let selected = select_bridges(&candidates, &small_agg, lora_covered, thresholds.budget);
    let covered: BTreeSet<(i32, String)> = selected
        .iter()
        .flat_map(|s| s.cells.iter().cloned())
        .collect();

    let mut regions: Vec<RegionCell> = small_agg
        .cells
        .iter()
        .map(|((layer, role), cell)| RegionCell {
            layer: *layer,
            role: role.clone(),
            target_energy: cell.target,
            target_share: cell.target / small_agg.total,
            response_share: if small_agg.response_total > 0.0 {
                cell.response / small_agg.response_total
            } else {
                0.0
            },
            reach_lora: cell.reach(),
            deficit_energy: cell.deficit(),
            deficit_share: cell.deficit() / small_agg.total,
            path_cos: cell.path_cos(),
            bridge_covered: covered.contains(&(*layer, role.clone())),
        })
        .collect();
    regions.sort_by_key(|r| (r.layer, r.role.clone()));

    let possibility = possibility(
        &small_agg,
        &candidates,
        lora_covered,
        deficit_total,
        &thresholds,
    );
    let sensitivity = sensitivity(&candidates, &thresholds);
    let mut output_candidates: Vec<BridgeCandidate> = candidates
        .iter()
        .filter(|c| c.candidate.status != CandidateStatus::Excluded)
        .map(|c| c.candidate.clone())
        .collect();
    output_candidates.truncate(thresholds.top);

    let missing_measurements = missing(&selected, &regions, &thresholds);
    let why = reasons(
        small,
        big,
        &small_agg,
        &big_agg,
        lora_covered,
        deficit_total,
        &possibility,
        &selected,
        cka,
        &thresholds,
    );

    let plan = FusionPlan {
        schema: SCHEMA_FUSION_PLAN.to_string(),
        created_at: created_at.to_string(),
        small: model_summary(small, &small_agg, lora_covered),
        big: model_summary(big, &big_agg, big_covered),
        corpus: small.corpus.id.clone(),
        assumptions: FusionAssumptions {
            cka_floor: thresholds.cka_floor,
            probe_floor: thresholds.probe_floor,
            path_floor: thresholds.path_floor,
            path_veto_floor: thresholds.path_veto_floor,
            min_tap: thresholds.min_tap,
            budget: thresholds.budget,
            supply_basis: "big_target_share_layers_0_to_tap".to_string(),
            reach_basis: "downstream_unreachable_target".to_string(),
        },
        regions,
        possibility,
        sensitivity,
        candidates: output_candidates,
        selected: selected.iter().map(|s| s.bridge.clone()).collect(),
        missing_measurements,
        why,
    };
    Ok(plan)
}
