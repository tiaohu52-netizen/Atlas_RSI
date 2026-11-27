//! `atlas.fitness/1` —— 四层硬门与测度内排序。
//!
//! 顺序固定为 `reachability → support_preservation → generalization →
//! identifiability → measure-specific ranking`。前一层失败，不许用后一层
//! 高分补救；缺测写 `missing`，不能被当成通过。
//!
//! 与 `verdict.rs` 的分工：`verdict` 在训练前看投影场；这里在训练后看
//! holdout 读数。两者都只读，不训练模型。

mod collect;
mod gates;
mod ranking;

#[cfg(test)]
mod pareto_tests;
#[cfg(test)]
mod tests;

pub use ranking::{pareto, rank};

use super::hidden::collect_drift;
use super::measure::{resolve_arm, FitnessMeasurement};
use super::types::*;
use crate::verdict::registry::OperatorRegistry;
use crate::verdict::VerdictConfidence;

use collect::{collect_damage, collect_generalization, collect_slices};
use gates::{
    generalization_gate, identifiability_gate, interaction_of, reachability_gate, support_gate,
    verdict_of, verdict_why,
};

/// 唯一测度；换测度必须换契约，不能在同一排序里混用。
const MEASURE: &str = "token_ce";

/// 损伤参考语料；当前测量用留出集，必须独立于训练集。
pub(crate) const REFERENCE: &str = "holdout";

/// 训练 loss 取最后多少步的均值，避免单步噪声。
pub(crate) const TRAIN_LOSS_WINDOW: usize = 10;

/// 判定一个测量臂。
pub fn evaluate(
    measurement: &FitnessMeasurement,
    mode: &str,
    thresholds: &FitnessThresholds,
    registry: &OperatorRegistry,
    run: &str,
    created_at: &str,
) -> Result<Fitness, String> {
    measurement.validate()?;
    thresholds.validate()?;
    let operator = resolve_arm(registry, mode)?.operator;
    let arm = measurement.arm(mode)?;
    let base = measurement.base_overall()?;

    let after = arm
        .after
        .get("__overall__")
        .ok_or_else(|| format!("臂 {mode} 缺 after.__overall__"))?;
    if after.n == 0 || !after.ce.is_finite() {
        return Err(format!("臂 {mode} 的 after.__overall__ 的 n/ce 无效"));
    }
    let overall_delta = *arm
        .delta_ce
        .get("__overall__")
        .ok_or_else(|| format!("臂 {mode} 缺 delta_ce.__overall__"))?;
    let overall_rho = *arm
        .rho
        .get("__overall__")
        .ok_or_else(|| format!("臂 {mode} 缺 rho.__overall__"))?;
    if !overall_delta.is_finite() || !overall_rho.is_finite() {
        return Err(format!("臂 {mode} 的 overall delta/rho 不是有限数"));
    }

    let slices = collect_slices(mode, arm)?;
    let coverage = FitnessCoverage {
        value: finite_opt("coverage", arm.field.coverage)?,
        basis: "structural_only".to_string(),
        capacity: finite_opt("capacity", arm.field.capacity)?,
        capacity_h: finite_opt("capacity_h", arm.field.capacity_h)?,
        capacity_basis: arm.field.capacity_basis.clone(),
        align_cos: finite_opt("align_cos", arm.field.align_cos)?,
        path_neg_share: finite_opt("path_neg_share", arm.field.path_neg_share)?,
        support: arm.ternary.clone(),
    };
    let damage = collect_damage(&slices, overall_delta)?;
    let drift_h = collect_drift(
        measurement.base_h.as_ref(),
        measurement.base_grad.as_ref(),
        arm.h.as_ref(),
    )?;
    let generalization = collect_generalization(arm, base, after)?;

    let mut missing = Vec::new();
    if drift_h.is_none() {
        missing.push("hidden_drift".to_string());
    }
    let (identifiability_gate, identifiability) = identifiability_gate(
        measurement,
        mode,
        &operator,
        overall_delta,
        thresholds,
        &mut missing,
    );
    let gates = vec![
        reachability_gate(&coverage, thresholds, &mut missing),
        support_gate(&damage, thresholds, &mut missing),
        generalization_gate(&generalization, thresholds, &mut missing),
        identifiability_gate,
    ];

    let (interaction, interaction_gate) =
        interaction_of(measurement, mode, overall_delta, registry);
    if interaction_gate {
        missing.push("component_arms".to_string());
    }

    let mut verdict = verdict_of(&gates);
    if verdict == FitnessStatus::Train && drift_h.is_none() {
        // Fit(A) = (reach_Θ, drift_H, gain_F)：H 缺测时三元组不完整，
        // 不能给 train。这里只降级，不新增没有标定的硬门。
        verdict = FitnessStatus::NeedsMeasurement;
    }
    let confidence = match verdict {
        FitnessStatus::StructurallyExcluded
        | FitnessStatus::SupportDamaged
        | FitnessStatus::Overfit => VerdictConfidence::High,
        FitnessStatus::Train => VerdictConfidence::Medium,
        FitnessStatus::NotIdentifiable | FitnessStatus::NeedsMeasurement => VerdictConfidence::Low,
    };
    let efficiency = coverage
        .value
        .filter(|value| *value > 0.0)
        .map(|value| overall_delta / value);

    missing.sort();
    missing.dedup();
    let mut why: Vec<String> = gates
        .iter()
        .map(|gate| format!("{}: {}", gate.name, gate.why))
        .collect();
    why.push(verdict_why(verdict, &damage, &generalization));
    why.push(match &drift_h {
        Some(drift) => format!(
            "H: rel_drift_mid {:.4}（tail {}，CKA {:.3}，signed {}）",
            drift.rel_drift_mid,
            format_opt(drift.slice_rel_drift.get("tail/body").copied()),
            drift.cka_mid,
            format_opt(drift.signed_overall)
        ),
        None => {
            "H: 缺 hidden drift 测量；Fit=(reach_Θ, drift_H, gain_F) 三元组不完整，不能给 train"
                .to_string()
        }
    });

    Ok(Fitness {
        schema: SCHEMA_FITNESS.to_string(),
        run: run.to_string(),
        model: measurement.model.clone(),
        corpus: measurement.corpus.clone(),
        operator: operator.to_string(),
        budget: Budget {
            steps: measurement.args.steps,
            lr: measurement.args.lr,
            rank: measurement.args.rank,
            alpha: measurement.args.alpha,
            seed: measurement.args.seed,
            train_chapters: measurement.args.train_chapters,
            holdout_chapters: measurement.args.holdout_chapters,
            trainable_params: measurement.args.trainable_params,
        },
        measure: MEASURE.to_string(),
        coverage,
        overall: OverallEffect {
            delta_ce: overall_delta,
            rho: overall_rho,
            n: after.n,
            hit_delta: arm.delta_hit.get("__overall__").copied(),
        },
        slices,
        efficiency,
        damage,
        drift_h,
        generalization,
        interaction,
        identifiability,
        gates,
        verdict,
        confidence,
        rank: None,
        pareto: None,
        missing_measurements: missing,
        assumptions: FitnessAssumptions {
            coverage_floor: thresholds.coverage_floor,
            capacity_floor: thresholds.capacity_floor,
            damage_floor: thresholds.damage_floor,
            generalization_floor: thresholds.generalization_floor,
            train_gap_floor: thresholds.train_gap_floor,
            identifiability_z: thresholds.identifiability_z,
        },
        why,
        created_at: created_at.to_string(),
    })
}

fn format_opt(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |number| format!("{number:.4}"))
}

pub(crate) fn finite_opt(name: &str, value: Option<f64>) -> Result<Option<f64>, String> {
    match value {
        Some(number) if !number.is_finite() => Err(format!("{name} 不是有限数")),
        other => Ok(other),
    }
}
