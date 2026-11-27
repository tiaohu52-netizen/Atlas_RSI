use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::super::measure::{ArmMeasurement, SliceEval};
use super::super::types::{Damage, FitnessSlice, Generalization, SliceDamage};
use super::{finite_opt, REFERENCE, TRAIN_LOSS_WINDOW};

pub(crate) fn collect_slices(
    mode: &str,
    arm: &ArmMeasurement,
) -> Result<BTreeMap<String, FitnessSlice>, String> {
    let mut slices = BTreeMap::new();
    for (key, delta) in &arm.delta_ce {
        if key == "__overall__" {
            continue;
        }
        if !delta.is_finite() {
            return Err(format!("臂 {mode} 的切片 {key} delta_ce 不是有限数"));
        }
        let rho = *arm
            .rho
            .get(key)
            .ok_or_else(|| format!("臂 {mode} 的切片 {key} 缺 rho"))?;
        if !rho.is_finite() {
            return Err(format!("臂 {mode} 的切片 {key} rho 不是有限数"));
        }
        let n = arm
            .after
            .get(key)
            .map(|eval| eval.n)
            .ok_or_else(|| format!("臂 {mode} 的切片 {key} 缺 after.n"))?;
        slices.insert(
            key.clone(),
            FitnessSlice {
                delta_ce: *delta,
                rho,
                n,
            },
        );
    }
    Ok(slices)
}

pub(crate) fn collect_damage(
    slices: &BTreeMap<String, FitnessSlice>,
    overall_delta: f64,
) -> Result<Damage, String> {
    let tail_body = slices
        .get("tail/body")
        .map(|slice| (-slice.delta_ce).max(0.0));
    let worst = slices
        .iter()
        .map(|(name, slice)| SliceDamage {
            slice: name.clone(),
            damage: (-slice.delta_ce).max(0.0),
        })
        .max_by(|left, right| {
            left.damage
                .partial_cmp(&right.damage)
                .unwrap_or(Ordering::Equal)
        });
    let damage = Damage {
        reference: REFERENCE.to_string(),
        tail_body: finite_opt("tail_body_damage", tail_body)?,
        overall: (-overall_delta).max(0.0),
        worst,
    };
    if !damage.overall.is_finite() {
        return Err("overall damage 不是有限数".to_string());
    }
    Ok(damage)
}

pub(crate) fn collect_generalization(
    arm: &ArmMeasurement,
    base: &SliceEval,
    after: &SliceEval,
) -> Result<Generalization, String> {
    if arm.loss_curve.iter().any(|value| !value.is_finite()) {
        return Err("loss_curve 含非有限数".to_string());
    }
    let window = arm.loss_curve.len().min(TRAIN_LOSS_WINDOW);
    let train_loss = if window == 0 {
        None
    } else {
        Some(
            arm.loss_curve[arm.loss_curve.len() - window..]
                .iter()
                .sum::<f64>()
                / window as f64,
        )
    };
    let holdout_ce = Some(after.ce);
    let base_holdout_ce = Some(base.ce);
    let holdout_delta = Some(after.ce - base.ce);
    let gap = train_loss.map(|loss| after.ce - loss);
    Ok(Generalization {
        train_loss,
        train_loss_basis: if window == 0 {
            "missing".to_string()
        } else {
            format!("mean_last_{window}")
        },
        holdout_ce,
        base_holdout_ce,
        holdout_delta,
        gap,
    })
}
