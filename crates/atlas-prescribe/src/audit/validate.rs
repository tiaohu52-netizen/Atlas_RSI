//! 审计产物自洽校验。
//!
//! 写盘前必须通过：`screen` 或下游报告消费 `atlas.audit/1` 时不再猜字段。

use std::collections::BTreeSet;

use super::types::{AuditArtifact, SCHEMA_AUDIT};

/// 校验审计产物的内部一致性。
pub fn validate(artifact: &AuditArtifact) -> Result<(), String> {
    if artifact.schema != SCHEMA_AUDIT {
        return Err(format!(
            "audit.schema 应为 {SCHEMA_AUDIT}，实际 {}",
            artifact.schema
        ));
    }
    if artifact.meta.construction != "read_only_audit" {
        return Err(format!(
            "audit.meta.construction 应为 read_only_audit，实际 {}",
            artifact.meta.construction
        ));
    }
    if artifact.steps.is_empty() {
        return Err("audit.steps 为空".to_string());
    }
    if artifact.steps[0].step != 0 {
        return Err("audit 的第一个 step 必须是 0".to_string());
    }
    let mut seen_rungs = BTreeSet::new();
    for rung in &artifact.rungs {
        if !seen_rungs.insert(rung.rung.as_str()) {
            return Err(format!("audit.rungs 档位重复：{}", rung.rung));
        }
        if rung.used_in_dynamics && rung.base_at_t0.is_none() {
            return Err(format!("{} 进入动力学但 t=0 读数为空", rung.rung));
        }
        if rung.used_in_dynamics && rung.reading_source != "trace_holdout_hits" {
            return Err(format!("{} 进入动力学但读数来源不是轨迹", rung.rung));
        }
    }
    let active: BTreeSet<&String> = artifact.manifest.rungs_in_dynamics.iter().collect();
    if active.len() != artifact.manifest.rungs_in_dynamics.len() {
        return Err("audit.manifest.rungs_in_dynamics 有重复".to_string());
    }
    for step in &artifact.steps {
        for rung in &step.rungs {
            if !seen_rungs.contains(rung.rung.as_str()) {
                return Err(format!("step {} 出现未声明档位 {}", step.step, rung.rung));
            }
        }
        if step.delta_distance.len() != active.len()
            || !step.delta_distance.keys().all(|key| active.contains(key))
        {
            return Err(format!(
                "step {} 的 delta_distance 键与动力学档位不一致",
                step.step
            ));
        }
        if step.sign.len() != active.len() || !step.sign.keys().all(|key| active.contains(key)) {
            return Err(format!("step {} 的 sign 键与动力学档位不一致", step.step));
        }
        if step.kappa.len() != active.len() || !step.kappa.keys().all(|key| active.contains(key)) {
            return Err(format!("step {} 的 kappa 键与动力学档位不一致", step.step));
        }
        let mixed = step.sign.values().any(|value| *value == Some(-1))
            && step.sign.values().any(|value| *value == Some(1));
        if mixed != step.mixed_sign {
            return Err(format!("step {} 的 mixed_sign 与符号不一致", step.step));
        }
        if step.step == 0
            && (step.delta_distance.values().any(Option::is_some)
                || step.sign.values().any(Option::is_some)
                || step.kappa.values().any(Option::is_some))
        {
            return Err("step 0 不应有 Δ/符号/κ".to_string());
        }
    }
    let rho_values: Vec<(u64, f64)> = artifact
        .steps
        .iter()
        .filter_map(|step| step.rho_model.map(|value| (step.step, value)))
        .collect();
    let computed_max = rho_values.iter().map(|(_, value)| *value).reduce(f64::max);
    let computed_first = rho_values
        .iter()
        .find(|(_, value)| *value > 1.0 + 1e-9)
        .map(|(step, _)| *step);
    match artifact.normalizer.status.as_str() {
        "missing" => {
            if artifact.normalizer.denominator.is_some() {
                return Err("normalizer.status=missing 但 denominator 非空".to_string());
            }
            if artifact.normalizer.first_exceeded_step.is_some() || computed_max.is_some() {
                return Err("normalizer.status=missing 但有 ρ_model 读数".to_string());
            }
        }
        "usable" | "exceeded" => {
            if artifact.normalizer.denominator.is_none() {
                return Err(format!(
                    "normalizer.status={} 但 denominator 为空",
                    artifact.normalizer.status
                ));
            }
            if artifact.normalizer.first_exceeded_step != computed_first {
                return Err(format!(
                    "normalizer.first_exceeded_step={:?} 与轨迹首次超界 {:?} 不一致",
                    artifact.normalizer.first_exceeded_step, computed_first
                ));
            }
            match (artifact.normalizer.max_rho_model, computed_max) {
                (Some(declared), Some(actual)) if (declared - actual).abs() <= 1e-9 => {}
                (None, None) => {}
                (declared, actual) => {
                    return Err(format!(
                        "normalizer.max_rho_model={declared:?} 与轨迹最大值 {actual:?} 不一致"
                    ));
                }
            }
            if artifact.normalizer.status == "usable" && computed_first.is_some() {
                return Err("ρ_model 已超过 1，normalizer.status 不能是 usable".to_string());
            }
            if artifact.normalizer.status == "exceeded" && computed_first.is_none() {
                return Err(
                    "normalizer.status=exceeded 但没有任何 step 的 ρ_model 超过 1".to_string(),
                );
            }
        }
        other => {
            return Err(format!(
                "normalizer.status 只能是 usable/exceeded/missing，实际 {other}"
            ));
        }
    }
    if artifact.fork.detected {
        let step = artifact
            .fork
            .step
            .ok_or_else(|| "fork.detected=true 但 step 为空".to_string())?;
        let entry = artifact
            .step(step)
            .ok_or_else(|| format!("fork.step={step} 不在 steps 中"))?;
        if !entry.mixed_sign {
            return Err(format!("fork.step={step} 不是混合符号 step"));
        }
    }
    if artifact.layers.len() != 4 {
        return Err(format!(
            "audit.layers 应有 4 条序列，实际 {}",
            artifact.layers.len()
        ));
    }
    for series in &artifact.layers {
        if series.steps.len() != artifact.steps.len() {
            return Err(format!(
                "layer {} 的 step 数 {} != audit step 数 {}",
                series.stratum,
                series.steps.len(),
                artifact.steps.len()
            ));
        }
        for (index, step) in series.steps.iter().enumerate() {
            if step.step != artifact.steps[index].step {
                return Err(format!("layer {} 的 step 顺序不一致", series.stratum));
            }
            if step.bins.len() != series.bins.len() {
                return Err(format!("layer {} 的 bin 数不一致", series.stratum));
            }
        }
    }
    let digest = super::types::content_digest(artifact);
    if artifact.digest != digest {
        return Err(format!(
            "audit.digest 不自洽：声明 {}，重算 {}",
            artifact.digest, digest
        ));
    }
    Ok(())
}
