//! 低秩可加算子（LoRA / delta）的闸门与候选组装。
//!
//! 可加低秩不把任何 token 打成不可达，因此 reachability 的结构事实是 1.0；
//! 真正的限制在秩截断（tax）与线性化可学余量（headroom）。没有目标模块时
//! 才是硬失败。delta adapter 与 LoRA 同属一个算子类，M1 共用这套测量，
//! 不另造一份没有独立探针的候选。

use std::collections::BTreeMap;

use crate::calibrate::{predict, Calibration, FeatureVector};
use crate::plan::{
    Candidate, CandidateStatus, Confidence, HeadroomEstimate, NullBand, Objective, Reachability,
    SelectionGain, TaxEstimate,
};
use crate::probe::ProbeArtifact;
use crate::profile::CorpusProfile;

use super::estimate::{build_profile, stop_rules};
use super::metrics::{bpc, clamp_interval, LowRankStats};
use super::needs::RungNeeds;
use super::{GateError, MEASURED_RUNGS, UNMEASURED_RUNGS};

pub(crate) fn candidate(
    probe: &ProbeArtifact,
    profile: &CorpusProfile,
    objective: &Objective,
    calibration: Option<&Calibration>,
    st: &LowRankStats,
    needs: &RungNeeds,
) -> Result<Candidate, GateError> {
    let target_ok = st.target_modules > 0;
    let (mut reach, gaps) = structural_reach(probe);
    if !target_ok {
        reach = 0.0;
    }
    let reachable = target_ok && reach + 1e-12 >= objective.reachability_floor;
    let reachability = Reachability {
        task_region: reach,
        interval: [reach, reach],
        by_rung: MEASURED_RUNGS
            .iter()
            .map(|r| (r.to_string(), Some(reach)))
            .chain(UNMEASURED_RUNGS.iter().map(|r| (r.to_string(), None)))
            .collect(),
        basis: "targetable_linear_param_fraction".to_string(),
        gaps,
    };

    // 探针的 linearized_gain 已经是沿 rank-r 截断方向测出的增益 ⇒ 直接是
    // headroom；tax 是全梯度增益与 rank-r 增益之差，不再乘一次秩能量。
    let tax = TaxEstimate {
        value: (st.full_gain_bpc - st.total_gain_bpc).max(0.0),
        interval: clamp_interval([
            st.full_interval_bpc[0] - st.total_interval_bpc[1],
            st.full_interval_bpc[1] - st.total_interval_bpc[0],
        ]),
        approx: "full_minus_rank_r_linearized_gain".to_string(),
        note: "tax 只计秩 r 截断造成的线性化 headroom 损失；不含优化误差".to_string(),
    };
    let headroom = HeadroomEstimate {
        value: st.total_gain_bpc,
        interval: st.total_interval_bpc,
        basis: "linearized_rank_r_hvp".to_string(),
    };

    // 零假设带 = 随机低秩子空间区间 + 实验矩阵 seed 噪声。
    let seed_band = calibration
        .map(|c| bpc(c.seed_spread_p90_nll, probe.corpus.tokens_per_char));
    let (seed_band_value, seed_source) = match seed_band {
        Some(value) => (value, "seed_spread_p90"),
        None => (0.0, "seed_spread_unmeasured"),
    };
    let mut null_q05 = st.null_interval_bpc[0] - seed_band_value / 2.0;
    let mut null_q95 = st.null_interval_bpc[1] + seed_band_value / 2.0;
    if null_q05 > null_q95 {
        std::mem::swap(&mut null_q05, &mut null_q95);
    }
    let null_band = NullBand {
        family: "random_low_rank_gradient_subspace".to_string(),
        seeds: probe.gradient.null_seeds,
        q05: null_q05.max(0.0),
        q50: st.null_gain_bpc,
        q95: null_q95.max(0.0),
        band_width: (null_q95 - null_q05).max(seed_band_value),
        sources: vec![
            "random_low_rank_gradient_subspace".to_string(),
            seed_source.to_string(),
        ],
    };

    let (pred, pred_interval, pred_basis) = match calibration {
        Some(cal) => {
            let features = FeatureVector::from_measurements(probe, profile)
                .map_err(|e| GateError::Calibration(e.to_string()))?;
            let value =
                predict(cal, &features).map_err(|e| GateError::Calibration(e.to_string()))?;
            (
                value,
                [value + cal.residuals.q05, value + cal.residuals.q95],
                "calibrated_loco".to_string(),
            )
        }
        None => (
            headroom.value,
            headroom.interval,
            "linearized_no_calibration".to_string(),
        ),
    };
    let effect = pred - null_band.q50;
    let effect_interval = [
        pred_interval[0] - null_band.q95,
        pred_interval[1] - null_band.q05,
    ];
    let identifiable = calibration.is_some()
        && target_ok
        && (effect_interval[0] > 0.0 || effect_interval[1] < 0.0)
        && effect.abs() > null_band.band_width;
    let selection_gain = SelectionGain {
        value: effect,
        interval: effect_interval,
        effect,
        identifiable,
        note: format!("预测增益来自 {pred_basis}；效应 = 预测 − null 中位数"),
    };

    let mut risks = Vec::new();
    if st.rank_energy < 0.8 {
        risks.push("rank_r_may_not_cover_high_entropy".to_string());
    }
    if st.covered_layers < probe.model.n_layers {
        risks.push(format!(
            "只覆盖 {}/{} 层，ssm-like 层可能未挂",
            st.covered_layers, probe.model.n_layers
        ));
    }
    if !target_ok {
        risks.push("no_target_modules".to_string());
    }
    for (role, share) in &reachability.gaps {
        risks.push(format!("reach_gap:{role}={share:.4}"));
    }
    if !reachable {
        risks.push(format!(
            "unreachable: reach {reach:.4} < floor {:.4}",
            objective.reachability_floor
        ));
    }

    let confidence = if !reachable {
        Confidence::Rejected
    } else if calibration.is_none() {
        Confidence::CoverageGap
    } else if identifiable && effect > 0.0 {
        Confidence::Identifiable
    } else {
        Confidence::NotIdentifiable
    };

    Ok(Candidate {
        method: "lora".to_string(),
        operator: "low_rank_additive".to_string(),
        budget: serde_json::json!({
            "rank": probe.gradient.rank,
            "targets": probe.gradient.modules.iter().filter(|m| m.target).map(|m| m.name.clone()).collect::<Vec<_>>(),
            "target_layers": st.covered_layers,
            "vram_gib": objective.budget.vram_gib,
            "minutes": objective.budget.minutes,
        }),
        status: if reachable {
            CandidateStatus::Eligible
        } else {
            CandidateStatus::Rejected
        },
        reachability,
        tax,
        headroom,
        profile: build_profile(needs, objective, "task_need_prior"),
        null: null_band,
        selection_gain,
        // lr / steps 需要曲率与 headroom 的独立探针；M1 没有，空表就是诚实的空表。
        hyperparameters: BTreeMap::new(),
        stop: stop_rules(objective),
        confidence,
        risks,
    })
}

/// 结构可达率 = 目标角色 t=0 梯度能量 / 全部非 lm_head 角色能量。
///
/// 这是 §8.8 的 `reachable_energy_frac` 的可复算版本：embed/ssm 的目标能量
/// 标准低秩目标到不了，必须显式进入 `gaps`。它仍然只是 t=0 的结构上界，
/// 不是训练后的真实捕获（`reach_func/supp/budget` 未测）。
fn structural_reach(probe: &ProbeArtifact) -> (f64, BTreeMap<String, f64>) {
    reach_from_energy(&probe.gradient.role_energy, &probe.model.targetable_roles)
}

fn reach_from_energy(
    energy: &BTreeMap<String, f64>,
    targetable_roles: &[String],
) -> (f64, BTreeMap<String, f64>) {
    let total: f64 = energy
        .iter()
        .filter(|(role, _)| role.as_str() != "lm_head")
        .map(|(_, e)| e)
        .sum();
    let targetable: f64 = targetable_roles
        .iter()
        .filter_map(|role| energy.get(role))
        .sum();
    let mut gaps = BTreeMap::new();
    if total > 0.0 {
        for (role, e) in energy {
            if role == "lm_head" || targetable_roles.iter().any(|r| r == role) {
                continue;
            }
            // 0 能量角色不是缺口：它没有可学的目标质量，报出来只会制造噪声。
            if *e > 0.0 {
                gaps.insert(role.clone(), e / total);
            }
        }
    }
    let reach = if total > 0.0 { targetable / total } else { 0.0 };
    (reach, gaps)
}

#[cfg(test)]
mod tests;
